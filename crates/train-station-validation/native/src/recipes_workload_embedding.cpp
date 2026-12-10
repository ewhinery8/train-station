// Independent ATen lookup/one_hot graph and momentum SGD; labels never pass through float.
#include "workload_common.hpp"

namespace workload {

WorkloadTask prepare_embedding(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    uint32_t const product = words.word();
    uint32_t const masked = words.word();
    uint32_t const fault = words.word();

    if (!words.exhausted() || header.flags != 0 || product > 1 || masked > 1 || fault > 3 ||
        inputs.size() != 2 + 3 * static_cast<size_t>(header.steps)) {
        invalid("invalid embedding workload settings");
    }
    if (inputs[0].scalar_type() != at::kFloat || inputs[1].scalar_type() != at::kFloat ||
        inputs[0].sizes() != at::IntArrayRef({5, 3}) ||
        inputs[1].sizes() != at::IntArrayRef({2})) {
        invalid("embedding parameter dtype or shape");
    }

    std::vector<at::Tensor> parameters{leaf(inputs[0], header.dtype), leaf(inputs[1], header.dtype)};
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(0.03125).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 2 + 3 * static_cast<size_t>(step);
        auto const& labels = inputs[cursor];
        if (labels.scalar_type() != at::kLong || labels.sizes() != at::IntArrayRef({2, 3}) ||
            inputs[cursor + 1].scalar_type() != at::kBool ||
            inputs[cursor + 1].sizes() != at::IntArrayRef({2, 3, 1}) ||
            inputs[cursor + 2].scalar_type() != at::kFloat ||
            inputs[cursor + 2].sizes() != at::IntArrayRef({2, 3, 3})) {
            invalid("embedding labels/mask/seed dtype or shape");
        }
        auto indices = labels.reshape({-1});
        auto one_hot_labels = fault == 3 ? (indices + 1).remainder(5) : indices;
        auto one_hot = at::one_hot(one_hot_labels, 5).to(header.dtype);
        auto lookup = fault == 2 ? at::embedding(parameters[0], labels, -1, true, false) :
            at::index_select(parameters[0], 0, indices).reshape({2, 3, 3});
        auto dense = at::matmul(one_hot, parameters[0]).reshape({2, 3, 3});
        auto selected = product != 0 ? dense : lookup;
        // The frequency fault must also affect the dense path without changing its values.
        if (fault == 2 && product != 0) {
            selected = lookup + (dense - lookup).detach();
        }
        auto output = masked != 0 && fault != 1 ? selected * inputs[cursor + 1].to(header.dtype) :
            selected;
        auto loss = (output * inputs[cursor + 2].to(header.dtype)).sum();
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(one_hot);
        pack.put(lookup);
        pack.put(dense);
        pack.put(output);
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
