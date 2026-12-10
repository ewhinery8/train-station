// Native BCE graph: ATen's logit loss, caller reductions and momentum SGD.
#include "workload_common.hpp"

namespace workload {

WorkloadTask prepare_bce(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    uint32_t const reduction = words.word();
    double const learning_rate = words.real();

    if (!words.exhausted() || (header.flags & ~kUnstableBce) != 0 || reduction > 2 ||
        !std::isfinite(learning_rate) || learning_rate < 0 ||
        inputs.size() != 2 + 3 * static_cast<size_t>(header.steps)) {
        invalid("invalid BCE workload settings");
    }

    std::vector<at::Tensor> parameters{leaf(inputs[0], header.dtype), leaf(inputs[1], header.dtype)};
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(learning_rate).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 2 + 3 * static_cast<size_t>(step);
        auto input = leaf(inputs[cursor], header.dtype);
        auto target = leaf(inputs[cursor + 1], header.dtype);
        auto logits = parameters[0] + input;
        at::Tensor terms;
        if ((header.flags & kUnstableBce) != 0) {
            auto probability = logits.sigmoid();
            terms = -(target * probability.log() + (1 - target) * (1 - probability).log());
        } else {
            terms = at::binary_cross_entropy_with_logits(
                logits, target, std::nullopt, std::nullopt, at::Reduction::None);
        }
        auto reduced = reduction == 0 ? terms : reduction == 1 ? terms.sum() : terms.mean();
        auto loss = reduction == 0 ?
            (reduced.reshape({-1}) * inputs[cursor + 2].to(header.dtype)).sum() : reduced;
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(logits);
        pack.put(terms);
        pack.put(reduced);
        pack.put(input.grad());
        pack.put(target.grad());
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
