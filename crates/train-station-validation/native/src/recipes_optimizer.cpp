#include "recipes_support.hpp"
#include "stateful.hpp"

#include <ATen/ATen.h>
#include <torch/utils.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace recipes {

at::Tensor optimizer_probe(std::vector<at::Tensor> const& inputs,
                           std::vector<uint8_t> const& attributes) {
    bool const adam = read_u32(attributes, 1) == 1;
    size_t const width = adam ? 4 : 3;
    size_t const coefficients = adam ? 8 : 2;
    if (inputs.size() != 32 * width + coefficients) {
        throw std::invalid_argument("optimizer probe arity");
    }
    size_t const scalar = 32 * width;
    std::vector<at::Tensor> outputs;
    outputs.reserve(32 * (width - 1));
    for (size_t parameter = 0; parameter < 32; ++parameter) {
        size_t const start = parameter * width;
        auto const& weight = inputs[start];
        auto const& gradient = inputs[start + 1];
        auto const& first = inputs[start + 2];
        if (!adam) {
            auto momentum = at::add(at::mul(inputs[scalar], first), gradient);
            outputs.push_back(at::sub(weight, at::mul(inputs[scalar + 1], momentum)));
            outputs.push_back(momentum);
            continue;
        }
        auto next_first =
            at::add(at::mul(inputs[scalar], first), at::mul(inputs[scalar + 2], gradient));
        auto next_second = at::add(at::mul(inputs[scalar + 1], inputs[start + 3]),
                                   at::mul(inputs[scalar + 3], at::mul(gradient, gradient)));
        auto first_hat = at::div(next_first, inputs[scalar + 6]);
        auto second_hat = at::div(next_second, inputs[scalar + 7]);
        auto denominator = at::add(at::sqrt(second_hat), inputs[scalar + 5]);
        outputs.push_back(
            at::sub(weight, at::mul(inputs[scalar + 4], at::div(first_hat, denominator))));
        outputs.push_back(next_first);
        outputs.push_back(next_second);
    }
    return at::cat(outputs, 0);
}

namespace {

std::vector<int64_t> adamw_shape(size_t parameter) {
    switch (parameter % 3) {
    case 0:
        return {64, 64};
    case 1:
        return {64};
    default:
        return {8, 64};
    }
}

std::array<float, 8> adamw_coefficients(size_t step) {
    float const learning_rate = 0.05f;
    float const beta1 = 0.9f;
    float const beta2 = 0.99f;
    auto power = [step](float beta) {
        double result = 1.0;
        double factor = beta;
        auto count = step;
        while (count != 0) {
            if (count & 1) {
                result *= factor;
            }
            factor *= factor;
            count >>= 1;
        }
        return result;
    };
    return {beta1,
            beta2,
            1.0f - beta1,
            1.0f - beta2,
            1.0f - learning_rate * 0.2f,
            1e-6f,
            static_cast<float>(std::sqrt(1.0 - power(beta2))),
            static_cast<float>(static_cast<double>(learning_rate) / (1.0 - power(beta1)))};
}

void adamw_observe(at::Tensor const& tensor, std::vector<int64_t>& packet) {
    packet.push_back(tensor.dim());
    packet.insert(packet.end(), tensor.sizes().begin(), tensor.sizes().end());
    packet.push_back(tensor.numel());
    auto const contiguous = tensor.contiguous();
    auto const* values = contiguous.const_data_ptr<float>();
    for (int64_t index = 0; index < tensor.numel(); ++index) {
        uint32_t word;
        std::memcpy(&word, values + index, 4);
        packet.push_back(word);
    }
}

} // namespace

namespace {

struct AdamWSnapshot {
    std::vector<at::Tensor> parameters, gradients, first, second;
    std::array<int64_t, 12> steps;
};

class PreparedAdamW final : public StatefulRecipe {
    std::vector<at::Tensor> inputs;
    uint32_t variant, control;
    size_t active;
    std::vector<at::Tensor> parameters, first, second;
    std::array<int64_t, 12> steps{};
    std::vector<AdamWSnapshot> snapshots;

  public:
    PreparedAdamW(std::vector<at::Tensor> const& initial, std::vector<uint8_t> const& attributes)
        : inputs(initial) {
        if (attributes.size() != 16 || read_u32(attributes, 1) != 1 ||
            read_u32(attributes, 2) > 2 || read_u32(attributes, 3) > 3) {
            throw std::invalid_argument(
                "B5 AdamW requires opcode 26, revision 1, variant and control");
        }
        require_n(inputs, 60, "B5 AdamW parameters and gradients");
        variant = read_u32(attributes, 2);
        control = read_u32(attributes, 3);
        active = (control & 1) != 0 ? 11u : 12u;
        for (size_t ordinal = 0; ordinal < inputs.size(); ++ordinal) {
            auto const& input = inputs[ordinal];
            if (input.scalar_type() != at::kFloat || !input.device().is_cpu() ||
                input.sizes().vec() != adamw_shape(ordinal % 12) || !input.is_contiguous() ||
                input.storage_offset() != 0) {
                throw std::invalid_argument("B5 AdamW input shape, dtype or layout differs");
            }
            if (ordinal >= 12 && ordinal % 12 == 10 && (control & 2) != 0) {
                auto const* values = input.const_data_ptr<float>();
                for (int64_t index = 0; index < input.numel(); ++index) {
                    uint32_t word;
                    std::memcpy(&word, values + index, 4);
                    if (word != 0) {
                        throw std::invalid_argument(
                            "B5 AdamW present-zero gradient must contain positive zero");
                    }
                }
            }
        }

        torch::NoGradGuard guard;
        for (size_t index = 0; index < 12; ++index) {
            parameters.push_back(inputs[index].clone());
            first.push_back(at::zeros_like(inputs[index]));
            second.push_back(at::zeros_like(inputs[index]));
        }
    }

    void invoke(bool capture) override {
        torch::NoGradGuard guard;
        snapshots.clear();
        for (size_t update = 0; update < 4; ++update) {
            auto const coefficients = adamw_coefficients(update + 1);
            for (size_t index = 0; index < active; ++index) {
                auto const& gradient = inputs[12 + 12 * update + index];
                ++steps[index];
                parameters[index].mul_(coefficients[4]);
                if (variant == 1) {
                    first[index].lerp_(gradient, coefficients[2]);
                    second[index]
                        .mul_(coefficients[1])
                        .addcmul_(gradient, gradient, coefficients[3]);
                    auto denominator =
                        at::add(at::div(at::sqrt(second[index]), coefficients[6]), coefficients[5]);
                    parameters[index].addcdiv_(first[index], denominator, -coefficients[7]);
                } else {
                    first[index].mul_(coefficients[0]);
                    first[index].add_(at::mul(gradient, coefficients[2]));
                    second[index].mul_(coefficients[1]);
                    second[index].add_(at::mul(at::square(gradient), coefficients[3]));
                    auto denominator =
                        at::add(at::div(at::sqrt(second[index]), coefficients[6]), coefficients[5]);
                    parameters[index].sub_(
                        at::mul(at::div(first[index], denominator), coefficients[7]));
                }
            }
            if (capture) {
                AdamWSnapshot snapshot;
                snapshot.steps = steps;
                for (size_t index = 0; index < 12; ++index) {
                    snapshot.parameters.push_back(parameters[index].clone());
                    snapshot.first.push_back(first[index].clone());
                    snapshot.second.push_back(second[index].clone());
                    snapshot.gradients.push_back(index < active ? inputs[12 + 12 * update + index]
                                                                : at::Tensor{});
                }
                snapshots.push_back(std::move(snapshot));
            }
        }
        for (auto const& parameter : parameters) {
            void const* volatile fence = parameter.data_ptr();
            (void)fence;
        }
    }

    std::vector<at::Tensor> publications() const override {
        auto values = parameters;
        values.insert(values.end(), first.begin(), first.end());
        values.insert(values.end(), second.begin(), second.end());
        return values;
    }

    at::Tensor observe() const override {
        if (snapshots.size() != 4) {
            throw std::invalid_argument("AdamW observation requires captured invocation");
        }
        std::vector<int64_t> packet{1, variant, control, 4, 12};
        for (auto const& snapshot : snapshots) {
            for (size_t index = 0; index < 12; ++index) {
                bool const present = snapshot.gradients[index].defined();
                packet.insert(packet.end(), {snapshot.steps[index], present ? 1 : 0});
                adamw_observe(snapshot.parameters[index], packet);
                if (present) {
                    adamw_observe(snapshot.gradients[index], packet);
                }
                adamw_observe(snapshot.first[index], packet);
                adamw_observe(snapshot.second[index], packet);
            }
        }
        return at::tensor(packet, at::TensorOptions().dtype(at::kLong));
    }
};

} // namespace

std::unique_ptr<StatefulRecipe> prepare_adamw(std::vector<at::Tensor> const& inputs,
                                              std::vector<uint8_t> const& attributes) {
    return std::make_unique<PreparedAdamW>(inputs, attributes);
}

at::Tensor frozen_adamw_probe(std::vector<at::Tensor> const& inputs,
                              std::vector<uint8_t> const& attributes) {
    if (attributes.size() != 16 || read_u32(attributes, 1) != 1 || read_u32(attributes, 2) > 2 ||
        read_u32(attributes, 3) > 3) {
        throw std::invalid_argument("B5 AdamW requires opcode 26, revision 1, variant and control");
    }
    require_n(inputs, 60, "B5 AdamW parameters and gradients");
    auto const variant = read_u32(attributes, 2);
    auto const control = read_u32(attributes, 3);
    auto const active = (control & 1) != 0 ? 11u : 12u;
    for (size_t ordinal = 0; ordinal < inputs.size(); ++ordinal) {
        auto const& input = inputs[ordinal];
        if (input.scalar_type() != at::kFloat || !input.device().is_cpu() ||
            input.sizes().vec() != adamw_shape(ordinal % 12) || !input.is_contiguous() ||
            input.storage_offset() != 0) {
            throw std::invalid_argument("B5 AdamW input shape, dtype or layout differs");
        }
        if (ordinal >= 12 && ordinal % 12 == 10 && (control & 2) != 0) {
            auto const* values = input.const_data_ptr<float>();
            for (int64_t index = 0; index < input.numel(); ++index) {
                uint32_t word;
                std::memcpy(&word, values + index, 4);
                if (word != 0) {
                    throw std::invalid_argument(
                        "B5 AdamW present-zero gradient must contain positive zero");
                }
            }
        }
    }
    torch::NoGradGuard guard;
    std::vector<at::Tensor> parameters, first, second;
    for (size_t index = 0; index < 12; ++index) {
        parameters.push_back(inputs[index].clone());
        first.push_back(at::zeros_like(inputs[index]));
        second.push_back(at::zeros_like(inputs[index]));
    }
    std::array<int64_t, 12> steps{};
    std::vector<int64_t> packet{1, variant, control, 4, 12};
    for (size_t update = 0; update < 4; ++update) {
        auto const coefficients = adamw_coefficients(update + 1);
        for (size_t index = 0; index < active; ++index) {
            auto const& gradient = inputs[12 + 12 * update + index];
            ++steps[index];
            parameters[index].mul_(coefficients[4]);
            if (variant == 1) {
                first[index].lerp_(gradient, coefficients[2]);
                second[index].mul_(coefficients[1]).addcmul_(gradient, gradient, coefficients[3]);
                auto denominator =
                    at::add(at::div(at::sqrt(second[index]), coefficients[6]), coefficients[5]);
                parameters[index].addcdiv_(first[index], denominator, -coefficients[7]);
            } else {
                first[index].mul_(coefficients[0]);
                first[index].add_(at::mul(gradient, coefficients[2]));
                second[index].mul_(coefficients[1]);
                second[index].add_(at::mul(at::square(gradient), coefficients[3]));
                auto denominator =
                    at::add(at::div(at::sqrt(second[index]), coefficients[6]), coefficients[5]);
                parameters[index].sub_(
                    at::mul(at::div(first[index], denominator), coefficients[7]));
            }
        }
        for (size_t index = 0; index < 12; ++index) {
            bool const present = index < active;
            packet.insert(packet.end(), {steps[index], present ? 1 : 0});
            adamw_observe(parameters[index], packet);
            if (present) {
                adamw_observe(inputs[12 + 12 * update + index], packet);
            }
            adamw_observe(first[index], packet);
            adamw_observe(second[index], packet);
        }
    }
    return at::tensor(packet, at::TensorOptions().dtype(at::kLong));
}

} // namespace recipes
