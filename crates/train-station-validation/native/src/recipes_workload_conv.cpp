// Workload kind `cnn_sgd` of graph probe opcode 19.
//
// x -> conv2d -> tanh -> max_pool2d(padding, dilation, ceil_mode) -> conv2d -> gelu(tanh)
// [+ pooled] -> avg_pool2d(count_include_pad, ceil_mode, divisor_override) -> mean over H, W ->
// linear -> mse, updated by torch::optim::SGD. Written from the ATen operations; nothing here
// follows the candidate's blocks.
#include "workload_common.hpp"

#include <bit>

namespace workload {

namespace {

struct ConvLayer {
  int64_t out_channels, kernel, stride, padding, dilation, groups;
};

ConvLayer read_conv(Words &words) {
  ConvLayer layer{};
  layer.out_channels = words.count();
  layer.kernel = words.count();
  layer.stride = words.count();
  layer.padding = words.count();
  layer.dilation = words.count();
  layer.groups = words.count();
  return layer;
}

struct Pool {
  int64_t size, step, border;
};

Pool read_pool(Words &words) {
  Pool pool{};
  pool.size = words.count();
  pool.step = words.count();
  pool.border = words.count();
  return pool;
}

bool switch_word(Words &words) {
  uint32_t const value = words.word();
  if (value > 1) {
    invalid("a pooling option switch is neither 0 nor 1");
  }
  return value == 1;
}

at::Tensor convolve(at::Tensor const &input, at::Tensor const &weight, at::Tensor const &bias,
                    ConvLayer const &layer) {
  return at::conv2d(input, weight, bias, {layer.stride, layer.stride},
                    {layer.padding, layer.padding}, {layer.dilation, layer.dilation},
                    layer.groups);
}

}  // namespace

WorkloadTask prepare_cnn(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    int64_t const batch = words.count(), channels = words.count();
    int64_t const height = words.count(), width = words.count();
    ConvLayer const conv1 = read_conv(words);
    Pool const max_pool = read_pool(words);
    ConvLayer const conv2 = read_conv(words);
    Pool const avg_pool = read_pool(words);
    bool const exclude = words.word() == 1;
    int64_t const outputs = words.count();
    double const learning_rate = words.real(), momentum = words.real();
    // Revision 3: the pooling options. A switch is 0 or 1; an absent override carries zero words.
    int64_t const max_dilation = words.count();
    bool const max_ceil = switch_word(words), avg_ceil = switch_word(words);
    bool const has_override = switch_word(words);
    uint64_t const override_low = words.word();
    uint64_t const override_bits = override_low | (static_cast<uint64_t>(words.word()) << 32);
    if (!has_override && override_bits != 0) {
        invalid("an absent divisor override carries a value");
    }
    if (max_dilation == 0 || (has_override && override_bits == 0)) {
        invalid("zero max pool dilation or divisor override");
    }
    std::optional<int64_t> divisor_override;
    if (has_override) {
        divisor_override = static_cast<int64_t>(override_bits);
    }
    bool const nesterov = (header.flags & kNesterov) != 0;
    bool const residual = (header.flags & kResidual) != 0;
    bool const zero_pad_max = (header.flags & kZeroPadMax) != 0;
    // Planted faults (reference only): the recipe drops one pooling option the spec asks for.
    uint32_t const drops = kDropMaxCeil | kDropMaxDilation | kDropAvgCeil | kDropDivisorOverride;
    if (std::popcount(header.flags & drops) > 1) {
        invalid("at most one pooling option may be dropped");
    }
    bool const used_max_ceil = max_ceil && (header.flags & kDropMaxCeil) == 0;
    int64_t const used_dilation = (header.flags & kDropMaxDilation) != 0 ? 1 : max_dilation;
    bool const used_avg_ceil = avg_ceil && (header.flags & kDropAvgCeil) == 0;
    std::optional<int64_t> const used_override =
        (header.flags & kDropDivisorOverride) != 0 ? std::nullopt : divisor_override;
    if (!words.exhausted() ||
        (header.flags & ~(kNesterov | kResidual | kZeroPadMax | drops)) != 0 || batch == 0 ||
        channels == 0 || height == 0 || width == 0 || outputs == 0) {
        invalid("malformed CNN workload attributes");
    }
    constexpr size_t kParameters = 6;
    if (inputs.size() != kParameters + static_cast<size_t>(header.steps) * 2) {
        invalid("CNN workload input count");
    }
    std::vector<at::Tensor> parameters;
    for (size_t index = 0; index < kParameters; ++index) {
        parameters.push_back(leaf(inputs[index], header.dtype));
    }
    using torch::optim::SGD;
    using torch::optim::SGDOptions;
    using torch::optim::SGDParamState;
    SGD optimizer(parameters, SGDOptions(learning_rate).momentum(momentum).nesterov(nesterov));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = kParameters + static_cast<size_t>(step) * 2;
        auto batch_input = leaf(inputs[cursor], header.dtype);
        auto batch_target = inputs[cursor + 1].to(header.dtype);
        auto hidden = at::tanh(convolve(batch_input, parameters[0], parameters[1], conv1));
        at::Tensor pooled;
        if (zero_pad_max) {
            // Planted fault: the border is zero, which beats an all-negative window.
            auto const border = max_pool.border;
            pooled =
                at::max_pool2d(at::constant_pad_nd(hidden, {border, border, border, border}, 0.0),
                               {max_pool.size, max_pool.size}, {max_pool.step, max_pool.step},
                               {0, 0}, {used_dilation, used_dilation}, used_max_ceil);
        } else {
            pooled = at::max_pool2d(
                hidden, {max_pool.size, max_pool.size}, {max_pool.step, max_pool.step},
                {max_pool.border, max_pool.border}, {used_dilation, used_dilation}, used_max_ceil);
        }
        auto second = at::gelu(convolve(pooled, parameters[2], parameters[3], conv2), "tanh");
        if (residual) {
            second = second + pooled;
        }
        auto averaged = at::avg_pool2d(
            second, {avg_pool.size, avg_pool.size}, {avg_pool.step, avg_pool.step},
            {avg_pool.border, avg_pool.border}, used_avg_ceil, !exclude, used_override);
        auto features = at::mean(averaged, {2, 3});
        auto output = at::linear(features, parameters[4], parameters[5]);
        auto loss = at::mse_loss(output, batch_target);
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(output);
        pack.put(pooled);
        pack.put(averaged);
        pack.put(features);
        pack.put(batch_input.grad());
        optimizer.step();
        pack.put_all(parameters);
        for (auto const& parameter : parameters) {
            auto* state = static_cast<SGDParamState*>(state_of(optimizer, parameter));
            pack.put(state ? state->momentum_buffer() : at::zeros_like(parameter));
        }
        optimizer.zero_grad();
    }
    co_yield WorkloadTask::Completed{pack.finish()};
    co_return at::Tensor{};
}

}  // namespace workload
