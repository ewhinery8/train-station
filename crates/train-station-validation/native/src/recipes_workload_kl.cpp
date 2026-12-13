// Native KL graph: explicitly sanitized ATen loss, caller reductions and momentum SGD.
#include "workload_common.hpp"

namespace workload {

WorkloadTask prepare_kl(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    uint32_t const reduction = words.word();
    double const learning_rate = words.real();
    uint32_t const fault = words.word();

    if (!words.exhausted() || header.flags != 0 || reduction > 3 || fault > 3 ||
        !std::isfinite(learning_rate) || learning_rate < 0 ||
        inputs.size() != 2 + 3 * static_cast<size_t>(header.steps)) {
        invalid("invalid KL workload settings");
    }

    std::vector<at::Tensor> parameters{leaf(inputs[0], header.dtype), leaf(inputs[1], header.dtype)};
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(learning_rate).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 2 + 3 * static_cast<size_t>(step);
        auto input = leaf(inputs[cursor], header.dtype);
        auto target = leaf(inputs[cursor + 1], header.dtype);
        auto log_input = parameters[0] + input;
        at::Tensor terms;
        auto zero = target == 0;
        if (fault == 3) {
            // Raw ATen intentionally differs in the zero-target value/VJP cells.
            terms = at::kl_div(log_input, target, at::Reduction::None, false);
        } else if (fault == 1) {
            terms = at::where(zero, 0, target * (target.log() - log_input));
        } else {
            auto safe_target = at::where(zero, 1, target);
            if (fault == 2) {
                terms = at::where(zero, 0, target * (safe_target.log() - log_input));
            } else {
                auto safe_input = at::where(zero, 0, log_input);
                terms = at::where(zero, 0,
                    at::kl_div(safe_input, safe_target, at::Reduction::None, false));
            }
        }
        auto reduced = reduction == 0 ? terms : reduction == 1 ? terms.sum() :
                       reduction == 2 ? terms.mean() : terms.sum() / terms.size(0);
        auto loss = reduction == 0 ?
            (reduced.reshape({-1}) * inputs[cursor + 2].to(header.dtype)).sum() : reduced;
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(log_input);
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
