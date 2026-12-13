// Workload kind `transformer_adam` of graph probe opcode 19.
//
// Explicit attention, not the fused scaled_dot_product_attention: softmax(masked_fill(q k^T /
// sqrt(d), !mask, -inf)) v with at::layer_norm, at::embedding, at::gelu(tanh) and
// torch::optim::Adam or AdamW. A query row with every key masked is NaN on this path.
#include "workload_common.hpp"

namespace workload {

namespace {

// The state of one optimizer family, read after each step.
template <typename Optimizer, typename State>
void put_state(Pack &pack, Optimizer &optimizer, std::vector<at::Tensor> const &parameters,
               bool amsgrad) {
  std::vector<at::Tensor> first, second, maximum, counts;
  for (auto const &parameter : parameters) {
    auto *state = static_cast<State *>(state_of(optimizer, parameter));
    first.push_back(state ? state->exp_avg() : at::zeros_like(parameter));
    second.push_back(state ? state->exp_avg_sq() : at::zeros_like(parameter));
    maximum.push_back(state ? state->max_exp_avg_sq() : at::zeros_like(parameter));
    counts.push_back(at::full({1}, state ? static_cast<double>(state->step()) : 0.0,
                              at::TensorOptions().dtype(pack.dtype)));
  }
  pack.put_all(parameters);
  pack.put_all(first);
  pack.put_all(second);
  if (amsgrad) {
    pack.put_all(maximum);
  }
  pack.put_all(counts);
}

}  // namespace

WorkloadTask prepare_transformer(std::vector<at::Tensor> const& inputs, Words words, Header header,
                                 uint32_t optimizer_word) {
    int64_t const vocabulary = words.count(), width = words.count(), heads = words.count();
    int64_t const hidden = words.count(), batch = words.count();
    int64_t const queries = words.count(), keys = words.count();
    uint32_t const mask_kind = words.word();
    uint32_t const tied_output = words.word(), table_fault = words.word();
    double const learning_rate = words.real(), beta1 = words.real(), beta2 = words.real();
    double const epsilon = words.real(), decay = words.real();
    bool const amsgrad = (header.flags & kAmsgrad) != 0;
    bool const gated = (header.flags & kZeroGate) != 0;
    bool const flipped = (header.flags & kFlipMask) != 0;
    bool const mask_after = (header.flags & kMaskAfterSoftmax) != 0;
    bool const omit_scale = (header.flags & kOmitScale) != 0;
    bool const adam = optimizer_word == kOptimizerAdam;
    bool const explicit_mask = mask_kind == 1;
    if (!words.exhausted() ||
        (header.flags & ~(kAmsgrad | kZeroGate | kFlipMask | kMaskAfterSoftmax | kOmitScale)) !=
            0 ||
        vocabulary == 0 || width == 0 || heads == 0 || hidden == 0 || batch == 0 || queries == 0 ||
        keys == 0 || mask_kind > 2 || width % heads != 0 || (!explicit_mask && queries != keys) ||
        tied_output > 1 || table_fault > 2 || (table_fault != 0 && tied_output == 0) ||
        (adam && decay != 0.0)) {
        invalid("malformed transformer workload attributes");
    }
    size_t const parameter_count = gated ? 18 : 17;
    size_t const per_step = explicit_mask ? 4 : 2;
    if (inputs.size() != parameter_count + static_cast<size_t>(header.steps) * per_step) {
        invalid("transformer workload input count");
    }
    std::vector<at::Tensor> parameters;
    for (size_t index = 0; index < parameter_count; ++index) {
        parameters.push_back(leaf(inputs[index], header.dtype));
    }
    auto const& table = parameters[0];
    auto norm = [&](at::Tensor const& x, size_t gain) {
        return at::layer_norm(x, {width}, parameters[gain], parameters[gain + 1], kNormEpsilon);
    };
    auto project = [&](at::Tensor const& x, size_t weight) {
        return at::linear(x, parameters[weight], parameters[weight + 1]);
    };
    int64_t const head_width = width / heads;
    auto split = [&](at::Tensor const& x, int64_t length) {
        return x.view({batch, length, heads, head_width}).transpose(1, 2);
    };
    using torch::optim::Adam;
    using torch::optim::AdamOptions;
    using torch::optim::AdamParamState;
    using torch::optim::AdamW;
    using torch::optim::AdamWOptions;
    using torch::optim::AdamWParamState;
    std::optional<Adam> adam_optimizer;
    std::optional<AdamW> adamw_optimizer;
    if (adam) {
        adam_optimizer.emplace(parameters, AdamOptions(learning_rate)
                                               .betas(std::make_tuple(beta1, beta2))
                                               .eps(epsilon)
                                               .weight_decay(0.0)
                                               .amsgrad(amsgrad));
    } else {
        adamw_optimizer.emplace(parameters, AdamWOptions(learning_rate)
                                                .betas(std::make_tuple(beta1, beta2))
                                                .eps(epsilon)
                                                .weight_decay(decay)
                                                .amsgrad(amsgrad));
    }
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = parameter_count + static_cast<size_t>(step) * per_step;
        auto const& ids = inputs[cursor];
        auto const& target = inputs[cursor + per_step - 1].to(header.dtype);
        auto lookup_table = table_fault == 2 ? table.detach() : table;
        auto embedded = at::embedding(lookup_table, ids);
        auto normalized = norm(embedded, 1);
        at::Tensor context = normalized, allowed;
        if (explicit_mask) {
            context = norm(at::embedding(lookup_table, inputs[cursor + 1]), 1);
            allowed = inputs[cursor + 2];
        } else {
            auto positions = at::arange(queries, at::TensorOptions().dtype(at::kLong));
            allowed = at::ge(positions.unsqueeze(1), positions.unsqueeze(0));
        }
        if (flipped) {
            allowed = at::logical_not(allowed);
        }
        auto q = split(project(normalized, 3), queries);
        auto k = split(project(context, 5), keys);
        auto v = split(project(context, 7), keys);
        auto scores = at::matmul(q, k.transpose(-2, -1)) *
                      (omit_scale ? 1.0 : 1.0 / std::sqrt(double(head_width)));
        at::Tensor probabilities;
        if (mask_after) {
            // Planted fault: the mask zeroes probabilities that were normalized over every key.
            probabilities = at::softmax(scores, -1) * allowed.to(header.dtype);
        } else {
            scores = scores.masked_fill(at::logical_not(allowed),
                                        -std::numeric_limits<double>::infinity());
            probabilities = at::softmax(scores, -1);
        }
        auto merged = at::matmul(probabilities, v).transpose(1, 2).reshape({batch, queries, width});
        auto attended = project(merged, 9);
        auto residual = embedded + attended;
        auto feed = project(at::gelu(project(norm(residual, 11), 13), "tanh"), 15);
        auto block = residual + feed;
        auto projection_table = table_fault == 1 ? table.detach() : table;
        auto output = tied_output ? at::linear(block, projection_table) : block;
        auto loss = at::mse_loss(output, target);
        if (gated) {
            double const coefficient = step < 2 ? 1.0 : 0.0;
            loss = loss + parameters.back().sum() * coefficient;
        }
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(output);
        pack.put(attended);
        if (tied_output) {
            pack.put(block);
            pack.put(embedded);
        }
        if (adam) {
            adam_optimizer->step();
            put_state<Adam, AdamParamState>(pack, *adam_optimizer, parameters, amsgrad);
            adam_optimizer->zero_grad();
        } else {
            adamw_optimizer->step();
            put_state<AdamW, AdamWParamState>(pack, *adamw_optimizer, parameters, amsgrad);
            adamw_optimizer->zero_grad();
        }
    }
    co_yield WorkloadTask::Completed{pack.finish()};
    co_return at::Tensor{};
}

}  // namespace workload
