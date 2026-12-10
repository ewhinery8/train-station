// Native loss-set graph: ATen losses, caller reductions, selected penalties and SGD.
#include "recipe_ids.hpp"
#include "workload_common.hpp"

namespace workload {

WorkloadTask prepare_regression(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    auto const loss_kind = static_cast<RegressionLoss>(words.word());
    uint32_t const reduction = words.word();
    double const threshold = words.real();
    double const l1 = words.real();
    double const l2 = words.real();
    double const learning_rate = words.real();
    bool const raw_zero_beta = (header.flags & kRawZeroBeta) != 0;
    if (!words.exhausted() || (header.flags & ~kRawZeroBeta) != 0 ||
        loss_kind > RegressionLoss::CosineDistance || reduction > 2 ||
        (raw_zero_beta && (loss_kind != RegressionLoss::SmoothAbsolute || threshold != 0)) ||
        !std::isfinite(threshold) || threshold < 0 ||
        (loss_kind == RegressionLoss::Huber && threshold == 0) || !std::isfinite(l1) || l1 < 0 ||
        !std::isfinite(l2) || l2 < 0 || !std::isfinite(learning_rate) || learning_rate < 0 ||
        inputs.size() != 3 + 3 * static_cast<size_t>(header.steps)) {
        invalid("invalid regression workload settings");
    }
    std::vector<at::Tensor> parameters;
    for (size_t index = 0; index < 3; ++index) {
        parameters.push_back(leaf(inputs[index], header.dtype));
    }
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(learning_rate).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 3 + 3 * static_cast<size_t>(step);
        auto input = leaf(inputs[cursor], header.dtype);
        auto target = inputs[cursor + 1].to(header.dtype);
        auto prediction = parameters[0] + input;
        at::Tensor terms;
        switch (loss_kind) {
        case RegressionLoss::MeanSquare:
            terms = at::mse_loss(prediction, target, at::Reduction::None);
            break;
        case RegressionLoss::Absolute:
            terms = at::l1_loss(prediction, target, at::Reduction::None);
            break;
        case RegressionLoss::Huber:
            terms = at::huber_loss(prediction, target, at::Reduction::None, threshold);
            break;
        case RegressionLoss::SmoothAbsolute:
            // Python functional.py routes beta == 0 to L1. The raw ATen/C++ functional call
            // instead has slope -1 at zero; keep that distinct entry point as a planted fault.
            terms = threshold == 0 && !raw_zero_beta
                        ? at::l1_loss(prediction, target, at::Reduction::None)
                        : at::smooth_l1_loss(prediction, target, at::Reduction::None, threshold);
            break;
        case RegressionLoss::CosineDistance:
            terms = 1 - at::cosine_similarity(prediction, target, -1, threshold);
            break;
        }
        auto reduced = reduction == 0 ? terms : reduction == 1 ? terms.sum() : terms.mean();
        auto objective = reduction == 0
                             ? (reduced.reshape({-1}) * inputs[cursor + 2].to(header.dtype)).sum()
                             : reduced;
        auto loss = objective + parameters[1].abs().sum() * l1 + parameters[1].square().sum() * l2;
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put(prediction);
        pack.put(terms);
        pack.put(reduced);
        pack.put(input.grad());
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
