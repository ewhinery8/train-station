// Independently composed input/forget/candidate/output equations; LSTMCell is a control.
#include "workload_common.hpp"

#include <tuple>

namespace workload {
namespace {

using State = std::tuple<at::Tensor, at::Tensor>;

State composed_lstm(std::vector<at::Tensor> const& parameters,
                    at::Tensor const& input, State const& state, bool swap_gates) {
    auto const& [hidden, previous_cell] = state;
    auto gates = (at::linear(input, parameters[0], parameters[2]) +
                  at::linear(hidden, parameters[1])).chunk(4, 1);
    auto input_gate = gates[swap_gates ? 1 : 0].sigmoid();
    auto forget_gate = gates[swap_gates ? 0 : 1].sigmoid();
    auto candidate = gates[2].tanh();
    auto output_gate = gates[3].sigmoid();
    auto cell = forget_gate * previous_cell + input_gate * candidate;
    return {output_gate * cell.tanh(), cell};
}

}  // namespace

WorkloadTask prepare_lstm(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    uint32_t const truncated = words.word();
    uint32_t const fault = words.word();
    uint32_t const native_cell = words.word();
    if (!words.exhausted() || header.flags != 0 || truncated > 1 || fault > 5 ||
        native_cell > 1 || (native_cell != 0 && fault != 0) ||
        inputs.size() != 3 + 8 * static_cast<size_t>(header.steps)) {
        invalid("invalid LSTM workload settings");
    }
    for (size_t index = 0; index < inputs.size(); ++index) {
        bool const shape_matches = index < 2 ? inputs[index].sizes() == at::IntArrayRef({8, 2})
            : index == 2 ? inputs[index].sizes() == at::IntArrayRef({8})
                         : inputs[index].sizes() == at::IntArrayRef({2, 2});
        if (inputs[index].scalar_type() != at::kFloat || !shape_matches) {
            invalid("LSTM input dtype or shape");
        }
    }
    std::vector<at::Tensor> parameters;
    torch::nn::LSTMCell cell{nullptr};
    if (native_cell != 0) {
        cell = torch::nn::LSTMCell(torch::nn::LSTMCellOptions(2, 2));
        cell->to(header.dtype);
        parameters = {cell->weight_ih, cell->weight_hh, cell->bias_ih};
        at::NoGradGuard no_grad;
        for (size_t index = 0; index < 3; ++index) {
            parameters[index].copy_(inputs[index].to(header.dtype));
        }
        // The candidate has one bias. Keep the native second bias fixed at zero.
        cell->bias_hh.zero_();
        cell->bias_hh.set_requires_grad(false);
    } else {
        for (size_t index = 0; index < 3; ++index) {
            parameters.push_back(leaf(inputs[index], header.dtype));
        }
    }
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(0.03125).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 3 + 8 * static_cast<size_t>(step);
        std::vector<at::Tensor> sequence;
        for (size_t index = cursor; index < cursor + 6; ++index) {
            sequence.push_back(leaf(inputs[index], header.dtype));
        }
        State state{sequence[0], sequence[1]};
        std::vector<at::Tensor> states;
        for (size_t time = 0; time < 4; ++time) {
            bool const cut = fault == 2 || (truncated != 0 && fault != 1);
            if (time == 2 && cut) {
                if (fault != 5) {
                    std::get<0>(state) = std::get<0>(state).detach();
                }
                if (fault != 4) {
                    std::get<1>(state) = std::get<1>(state).detach();
                }
            }
            state = native_cell != 0 ? cell->forward(sequence[time + 2], state)
                : composed_lstm(parameters, sequence[time + 2], state, fault == 3);
            states.push_back(std::get<0>(state));
            states.push_back(std::get<1>(state));
        }
        auto loss = (std::get<0>(state) * inputs[cursor + 6].to(header.dtype)).sum() +
                    (std::get<1>(state) * inputs[cursor + 7].to(header.dtype)).sum();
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
