// Four shared-parameter Elman steps, midpoint truncation and momentum SGD.
#include "workload_common.hpp"

namespace workload {

WorkloadTask prepare_rnn(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    uint32_t const truncated = words.word();
    uint32_t const fault = words.word();
    if (!words.exhausted() || header.flags != 0 || truncated > 1 || fault > 2 ||
        inputs.size() != 3 + 6 * static_cast<size_t>(header.steps)) {
        invalid("invalid RNN workload settings");
    }
    for (size_t index = 0; index < inputs.size(); ++index) {
        bool const shape_matches = index == 2 ? inputs[index].sizes() == at::IntArrayRef({2})
                                              : inputs[index].sizes() == at::IntArrayRef({2, 2});
        if (inputs[index].scalar_type() != at::kFloat || !shape_matches) {
            invalid("RNN input dtype or shape");
        }
    }
    std::vector<at::Tensor> parameters;
    for (size_t index = 0; index < 3; ++index) {
        parameters.push_back(leaf(inputs[index], header.dtype));
    }
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(0.03125).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 3 + 6 * static_cast<size_t>(step);
        std::vector<at::Tensor> sequence;
        for (size_t index = cursor; index < cursor + 5; ++index) {
            sequence.push_back(leaf(inputs[index], header.dtype));
        }
        auto hidden = sequence[0];
        std::vector<at::Tensor> states;
        for (size_t time = 0; time < 4; ++time) {
            bool const cut = fault == 2 || (truncated != 0 && fault != 1);
            if (time == 2 && cut) {
                hidden = hidden.detach();
            }
            hidden = (at::linear(sequence[time + 1], parameters[0], parameters[2]) +
                      at::linear(hidden, parameters[1])).tanh();
            states.push_back(hidden);
        }
        auto loss = (hidden * inputs[cursor + 5].to(header.dtype)).sum();
        loss.backward();
        pack.put(loss);
        put_flags(pack, parameters);
        for (auto const& parameter : parameters) {
            pack.put(grad_or_zeros(parameter));
        }
        pack.put_all(states);
        put_flags(pack, sequence);
        for (auto const& input : sequence) {
            pack.put(grad_or_zeros(input));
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
