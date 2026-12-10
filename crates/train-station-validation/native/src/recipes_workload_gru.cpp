// Independently composed reset/update/new equations; GRUCell is a separate control.
#include "workload_common.hpp"

#include <utility>

namespace workload {
namespace {

at::Tensor composed_gru(std::vector<at::Tensor> const& parameters,
                        std::pair<at::Tensor, at::Tensor> const& state, bool wrong_reset) {
    auto const& [input, hidden] = state;
    auto from_input = at::linear(input, parameters[0], parameters[2]).chunk(3, 1);
    auto from_hidden = at::linear(hidden, parameters[1], parameters[3]).chunk(3, 1);
    auto reset = (from_input[0] + from_hidden[0]).sigmoid();
    auto update = (from_input[1] + from_hidden[1]).sigmoid();
    // The wrong side is W_hn(r*h)+b_hn, rather than r*(W_hn*h+b_hn).
    auto recurrent = wrong_reset
        ? at::linear(reset * hidden, parameters[1].narrow(0, 4, 2),
                     parameters[3].narrow(0, 4, 2))
        : reset * from_hidden[2];
    auto candidate = (from_input[2] + recurrent).tanh();
    return (1.0 - update) * candidate + update * hidden;
}

}  // namespace

WorkloadTask prepare_gru(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    uint32_t const truncated = words.word();
    uint32_t const fault = words.word();
    uint32_t const native_cell = words.word();
    if (!words.exhausted() || header.flags != 0 || truncated > 1 || fault > 3 ||
        native_cell > 1 || (native_cell != 0 && fault != 0) ||
        inputs.size() != 4 + 6 * static_cast<size_t>(header.steps)) {
        invalid("invalid GRU workload settings");
    }
    for (size_t index = 0; index < inputs.size(); ++index) {
        bool const shape_matches = index < 2 ? inputs[index].sizes() == at::IntArrayRef({6, 2})
            : index < 4 ? inputs[index].sizes() == at::IntArrayRef({6})
                        : inputs[index].sizes() == at::IntArrayRef({2, 2});
        if (inputs[index].scalar_type() != at::kFloat || !shape_matches) {
            invalid("GRU input dtype or shape");
        }
    }
    std::vector<at::Tensor> parameters;
    torch::nn::GRUCell cell{nullptr};
    if (native_cell != 0) {
        cell = torch::nn::GRUCell(torch::nn::GRUCellOptions(2, 2));
        cell->to(header.dtype);
        parameters = cell->parameters();
        at::NoGradGuard no_grad;
        for (size_t index = 0; index < 4; ++index) {
            parameters[index].copy_(inputs[index].to(header.dtype));
        }
    } else {
        for (size_t index = 0; index < 4; ++index) {
            parameters.push_back(leaf(inputs[index], header.dtype));
        }
    }
    torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(0.03125).momentum(0.5));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        size_t const cursor = 4 + 6 * static_cast<size_t>(step);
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
            hidden = native_cell != 0 ? cell->forward(sequence[time + 1], hidden)
                : composed_gru(parameters, {sequence[time + 1], hidden}, fault == 3);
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
