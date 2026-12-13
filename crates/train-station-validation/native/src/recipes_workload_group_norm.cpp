// Native GroupNorm with per-channel affine parameters, seeded VJP and momentum SGD.
#include "workload_common.hpp"

namespace workload {

WorkloadTask prepare_group_norm(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    int64_t const groups = words.count();
    int64_t const spatial = words.count();
    uint32_t const fault = words.word();
    if (!words.exhausted() || header.flags != 0 || (groups != 1 && groups != 2 && groups != 4) ||
        (spatial != 1 && spatial != 2) || fault > 2 ||
        inputs.size() != 2 + 2 * static_cast<size_t>(header.steps)) {
        invalid("invalid GroupNorm workload settings");
    }
    std::vector<at::Tensor> parameters;
    for (size_t index = 0; index < 2; ++index) {
        if (inputs[index].scalar_type() != at::kFloat || inputs[index].sizes() != at::IntArrayRef({4})) {
            invalid("GroupNorm parameter dtype or shape");
        }
        parameters.push_back(leaf(inputs[index], header.dtype));
    }
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(0.03125).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 2 + 2 * static_cast<size_t>(step);
        for (size_t index = cursor; index < cursor + 2; ++index) {
            if (inputs[index].scalar_type() != at::kFloat ||
                inputs[index].sizes() != at::IntArrayRef({2, 4, spatial})) {
                invalid("GroupNorm input/seed dtype or shape");
            }
        }
        auto input = leaf(inputs[cursor], header.dtype);
        int64_t const actual_groups = fault == 1 ? (groups == 1 ? 2 : groups / 2) : groups;
        double const epsilon = fault == 2 ? 0.01 : static_cast<double>(1e-5f);
        auto output = at::group_norm(input, actual_groups, parameters[0], parameters[1], epsilon, false);
        auto loss = (output * inputs[cursor + 1].to(header.dtype)).sum();
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(output);
        pack.put(input.grad());
        {
            torch::NoGradGuard no_grad;
            auto grouped = input.reshape({2, actual_groups, -1});
            auto inverse = (at::var(grouped, std::vector<int64_t>{2}, false, true) + epsilon).rsqrt();
            auto scale = inverse.expand_as(grouped).reshape_as(input) * parameters[0].reshape({1, 4, 1});
            auto mean = grouped.mean(2, true).expand_as(grouped).reshape_as(input);
            auto affine_input = scale * input;
            auto affine_offset = parameters[1].reshape({1, 4, 1}) - scale * mean;
            auto seed = inputs[cursor + 1].to(header.dtype);
            pack.put(scale * seed);
            pack.put(affine_input);
            pack.put(affine_offset);
            pack.put(affine_input * seed);
            pack.put(affine_offset * seed);
        }
        optimizer.step();
        pack.put_all(parameters);
        for (auto const& parameter : parameters) {
            auto* state = static_cast<torch::optim::SGDParamState*>(state_of(optimizer, parameter));
            pack.put(state ? state->momentum_buffer() : at::zeros_like(parameter));
        }
        optimizer.zero_grad();
    }
    co_yield WorkloadTask::Completed{pack.finish()};
    co_return at::Tensor{};
}

}  // namespace workload
