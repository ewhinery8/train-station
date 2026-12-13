// Workload kind `norm_bn` of graph probe opcode 19.
//
// Flat: x -> linear -> batch_norm -> gelu(tanh) -> * keep -> linear -> layer_norm|rms_norm -> mse.
// Spatial: x -> batch_norm -> gelu(tanh) -> * keep -> mean over H, W -> linear -> final norm.
// at::batch_norm(training = true) updates the running statistics (unbiased variance, the
// momentum weights the batch statistic); the trailing evaluation pass uses training = false.
// Written from the ATen operations; the dropout masks are imported keep-scale tensors.
#include "workload_common.hpp"

namespace workload {

namespace {

using torch::optim::SGD;
using torch::optim::SGDOptions;
using torch::optim::SGDParamState;

/// The attribute words of a `norm_bn` workload after the common header, in wire order.
struct NormAttributes {
  int64_t batch;
  int64_t channels;
  int64_t features;
  int64_t height;
  int64_t width;
  int64_t out_width;
  int64_t eval_rows;
  double momentum;
  double rate;
  double learning_rate;
  double sgd_momentum;
  bool nesterov;
  bool biased;
  bool eval_batch;
  bool rms;

  bool spatial() const { return height > 0; }
  bool dropout() const { return rate > 0.0; }
  /// Leaves trained by SGD: the optional front linear, the batch-norm affine, the head and the
  /// final norm's gain (and shift unless RMS).
  size_t parameter_count() const { return (spatial() ? 6 : 8) - (rms ? 1 : 0); }
  /// Parameters plus the running mean and variance that follow them in the inputs.
  size_t entries() const { return parameter_count() + 2; }
  /// Inputs of one update: data, target and, with dropout, the keep-scale mask.
  size_t per_step() const { return dropout() ? 3 : 2; }
};

NormAttributes read_norm_attributes(Words& words, Header header) {
    NormAttributes attributes{};
    attributes.batch = words.count();
    attributes.channels = words.count();
    attributes.features = words.count();
    attributes.height = words.count();
    attributes.width = words.count();
    attributes.out_width = words.count();
    attributes.eval_rows = words.count();
    attributes.momentum = words.real();
    attributes.rate = words.real();
    words.word(); // dropout seed, low word: the candidate's key, unused here
    words.word(); // dropout seed, high word
    attributes.learning_rate = words.real();
    attributes.sgd_momentum = words.real();
    attributes.nesterov = (header.flags & kNesterov) != 0;
    attributes.biased = (header.flags & kBiasedVariance) != 0;
    attributes.eval_batch = (header.flags & kEvalBatchStatistics) != 0;
    attributes.rms = (header.flags & kRmsNorm) != 0;
    return attributes;
}

void validate_norm(NormAttributes const &attributes, Words const &words, Header const &header,
                   size_t input_count) {
  constexpr uint32_t kNormFlags = kNesterov | kBiasedVariance | kEvalBatchStatistics | kRmsNorm;
  bool const spatial = attributes.spatial();
  if (!words.exhausted() || (header.flags & ~kNormFlags) != 0 || attributes.batch < 2 ||
      attributes.channels == 0 || attributes.out_width == 0 || attributes.eval_rows < 2 ||
      (spatial && attributes.width == 0) || (!spatial && attributes.features == 0)) {
    invalid("malformed normalization workload attributes");
  }
  if (input_count !=
      attributes.entries() + static_cast<size_t>(header.steps) * attributes.per_step() + 1) {
    invalid("normalization workload input count");
  }
}

std::vector<at::Tensor> make_parameters(std::vector<at::Tensor> const &inputs,
                                        Header const &header, size_t parameter_count) {
  std::vector<at::Tensor> parameters;
  for (size_t index = 0; index < parameter_count; ++index) {
    parameters.push_back(leaf(inputs[index], header.dtype));
  }
  return parameters;
}

/// One `norm_bn` run: the trained leaves, the batch-norm running statistics and the SGD state.
class NormWorkload {
 public:
  NormWorkload(std::vector<at::Tensor> const &inputs, Header const &header,
               NormAttributes const &attributes)
      : inputs_(inputs),
        header_(header),
        attributes_(attributes),
        first_(attributes.spatial() ? 0 : 2),
        parameters_(make_parameters(inputs, header, attributes.parameter_count())),
        running_mean_(inputs[attributes.parameter_count()].to(header.dtype).detach().clone()),
        running_var_(inputs[attributes.parameter_count() + 1].to(header.dtype).detach().clone()),
        optimizer_(parameters_, SGDOptions(attributes.learning_rate)
                                    .momentum(attributes.sgd_momentum)
                                    .nesterov(attributes.nesterov)) {}

  std::vector<at::Tensor> publications() const { return parameters_; }

  /// One forward, backward and SGD update, recorded into `pack` in layout-table order.
  void train_step(int64_t step, Pack &pack) {
    size_t const cursor = attributes_.entries() + static_cast<size_t>(step) * attributes_.per_step();
    auto batch_input = leaf(inputs_[cursor], header_.dtype);
    auto batch_target = inputs_[cursor + 1].to(header_.dtype);
    auto normalized = normalize(front(batch_input), true);
    auto activated = at::gelu(normalized, "tanh");
    if (attributes_.dropout()) {
      activated = activated * inputs_[cursor + 2].to(header_.dtype);
    }
    auto output = finish(activated);
    auto loss = at::mse_loss(output, batch_target);
    loss.backward();
    pack.put(loss);
    put_flags(pack, parameters_);
    for (auto const &parameter : parameters_) {
      pack.put(grad_or_zeros(parameter));
    }
    pack.put(output);
    pack.put(normalized);
    pack.put(batch_input.grad());
    optimizer_.step();
    pack.put_all(parameters_);
    for (auto const &parameter : parameters_) {
      auto *state = static_cast<SGDParamState *>(state_of(optimizer_, parameter));
      pack.put(state ? state->momentum_buffer() : at::zeros_like(parameter));
    }
    pack.put(running_mean_);
    pack.put(running_var_);
    optimizer_.zero_grad();
  }

  /// The trailing inference pass over the last input: no gradients, no dropout.
  void evaluate(Pack &pack) {
    torch::NoGradGuard no_grad;
    auto evaluated = at::gelu(
        normalize(front(inputs_.back().to(header_.dtype)), attributes_.eval_batch), "tanh");
    pack.put(finish(evaluated));
    pack.put(running_mean_);
    pack.put(running_var_);
  }

 private:
  at::Tensor front(at::Tensor const &input) const {
    return attributes_.spatial() ? input : at::linear(input, parameters_[0], parameters_[1]);
  }

  at::Tensor normalize(at::Tensor const &h, bool training) {
    if (training && attributes_.biased) {
      return normalize_biased(h);
    }
    return at::batch_norm(h, parameters_[first_], parameters_[first_ + 1], running_mean_,
                          running_var_, training, attributes_.momentum, kNormEpsilon, false);
  }

  /// Planted fault: the running variance takes the biased batch variance. The operation
  /// updates a scratch copy (autograd saves the tensor it is given and refuses a later
  /// in-place change of it); the biased update then lands in the real running variance.
  at::Tensor normalize_biased(at::Tensor const &h) {
    at::Tensor const old_variance = running_var_.clone();
    at::Tensor scratch = running_var_.clone();
    auto result = at::batch_norm(h, parameters_[first_], parameters_[first_ + 1], running_mean_,
                                 scratch, true, attributes_.momentum, kNormEpsilon, false);
    std::vector<int64_t> others;
    for (int64_t dim = 0; dim < h.dim(); ++dim) {
      if (dim != 1) {
        others.push_back(dim);
      }
    }
    auto const batch_variance = at::var(h.detach(), others, false, false);
    running_var_.copy_(old_variance * (1.0 - attributes_.momentum) +
                       batch_variance * attributes_.momentum);
    return result;
  }

  at::Tensor finish(at::Tensor activated) const {
    if (attributes_.spatial()) {
      activated = at::mean(activated, {2, 3});
    }
    auto projected = at::linear(activated, parameters_[first_ + 2], parameters_[first_ + 3]);
    if (attributes_.rms) {
      return at::rms_norm(projected, {attributes_.out_width}, parameters_[first_ + 4],
                          static_cast<double>(std::numeric_limits<float>::epsilon()));
    }
    return at::layer_norm(projected, {attributes_.out_width}, parameters_[first_ + 4],
                          parameters_[first_ + 5], kNormEpsilon);
  }

  std::vector<at::Tensor> const &inputs_;
  Header const &header_;
  NormAttributes attributes_;
  size_t first_;
  std::vector<at::Tensor> parameters_;
  at::Tensor running_mean_;
  at::Tensor running_var_;
  SGD optimizer_;
};

}  // namespace

WorkloadTask prepare_norm(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    NormAttributes const attributes = read_norm_attributes(words, header);
    validate_norm(attributes, words, header, inputs.size());
    NormWorkload workload(inputs, header, attributes);
    bool const capture = co_yield workload.publications();
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        workload.train_step(step, pack);
    }
    workload.evaluate(pack);
    co_yield WorkloadTask::Completed{pack.finish()};
    co_return at::Tensor{};
}

}  // namespace workload
