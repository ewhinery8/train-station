#include "recipe_ids.hpp"
#include "recipes_support.hpp"
#include "stateful.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/optim/sgd.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace recipes {

namespace {

bool dims_broadcast(int64_t left, int64_t right) {
    return left == right || left == 1 || right == 1;
}

} // namespace

at::Tensor bmm_recipe(std::vector<at::Tensor> const& inputs) {
    if (inputs.size() != 2) {
        throw std::invalid_argument("bmm requires two inputs");
    }
    if (inputs[0].dim() != 3 || inputs[1].dim() != 3) {
        reject_kind(REFERENCE_KIND_SHAPE, "bmm requires rank-3 operands");
    }
    if (inputs[0].size(0) != inputs[1].size(0)) {
        reject_kind(REFERENCE_KIND_SHAPE, "bmm batch sizes differ");
    }
    if (inputs[0].size(2) != inputs[1].size(1)) {
        reject_kind(REFERENCE_KIND_SHAPE, "bmm contraction dimensions differ");
    }
    return at::bmm(inputs[0], inputs[1]);
}

at::Tensor linear_recipe(std::vector<at::Tensor> const& inputs) {
    if (inputs.size() != 2 && inputs.size() != 3) {
        throw std::invalid_argument("linear requires input, weight, and an optional bias");
    }
    if (inputs[0].dim() < 1 || (inputs[1].dim() != 1 && inputs[1].dim() != 2)) {
        reject_kind(REFERENCE_KIND_SHAPE, "linear weight must be rank 1 or 2");
    }
    int64_t const features = inputs[0].size(inputs[0].dim() - 1);
    int64_t const weight_features = inputs[1].dim() == 1 ? inputs[1].size(0) : inputs[1].size(1);

    if (features != weight_features) {
        reject_kind(REFERENCE_KIND_SHAPE, "linear weight features differ from the input");
    }
    if (inputs.size() == 3) {
        // The 2D bias path calls addmm, whose result cannot expand to fit the bias.
        if (inputs[0].dim() == 2) {
            if (inputs[1].dim() != 2) {
                reject_kind(REFERENCE_KIND_SHAPE,
                            "linear with a fused bias requires a matrix weight");
            }
            auto const& bias = inputs[2];

            if (bias.dim() > 2) {
                reject_kind(REFERENCE_KIND_SHAPE, "linear bias rank exceeds the addmm result rank");
            }
            for (int64_t axis = 0; axis < bias.dim(); ++axis) {
                int64_t const output_axis = 2 - bias.dim() + axis;
                int64_t const extent = output_axis == 0 ? inputs[0].size(0) : inputs[1].size(0);

                if (bias.size(axis) != 1 && bias.size(axis) != extent) {
                    reject_kind(REFERENCE_KIND_SHAPE,
                                "linear bias does not expand to the addmm result");
                }
            }
        }
        return at::linear(inputs[0], inputs[1], inputs[2]);
    }
    return at::linear(inputs[0], inputs[1], std::nullopt);
}

void require_matmul(at::Tensor const& left, at::Tensor const& right) {
    if (left.dim() < 1 || right.dim() < 1) {
        reject_kind(REFERENCE_KIND_SHAPE, "matmul requires at least 1D operands");
    }
    bool const left_vector = left.dim() == 1;
    bool const right_vector = right.dim() == 1;
    int64_t const contracted = left.size(left.dim() - 1);
    int64_t const right_k = right_vector ? right.size(0) : right.size(right.dim() - 2);
    if (contracted != right_k) {
        reject_kind(REFERENCE_KIND_SHAPE, "matmul contraction dimensions differ");
    }
    int64_t const left_batch = left_vector ? 0 : left.dim() - 2;
    int64_t const right_batch = right_vector ? 0 : right.dim() - 2;
    int64_t const rank = std::max(left_batch, right_batch);
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t const left_dim =
            axis < rank - left_batch ? 1 : left.size(axis - (rank - left_batch));
        int64_t const right_dim =
            axis < rank - right_batch ? 1 : right.size(axis - (rank - right_batch));
        if (!dims_broadcast(left_dim, right_dim)) {
            reject_kind(REFERENCE_KIND_SHAPE, "matmul batch dimensions are not broadcastable");
        }
    }
}

namespace {

#include "recipes_construction_probe.inc"
#include "recipes_functional_item.inc"
#include "recipes_handoff_probe.inc"
#include "recipes_iteration.inc"
#include "recipes_memory_probe.inc"
#include "recipes_practical.inc"

at::Tensor two_layer(std::vector<at::Tensor> const& inputs,
                     std::vector<uint8_t> const& attributes) {
    require_n(inputs, 5, "two-layer graph requires two weight/bias pairs and one input");
    if (attributes.size() != 8 || read_u32(attributes, 1) != 1) {
        throw std::invalid_argument("two-layer graph requires opcode 28 and revision 1");
    }
    for (size_t index = 0; index < inputs.size(); ++index) {
        int64_t const rank = index == 1 || index == 3 ? 1 : 2;
        if (inputs[index].scalar_type() != at::kFloat || !inputs[index].device().is_cpu() ||
            inputs[index].dim() != rank) {
            throw std::invalid_argument(
                "two-layer graph requires F32 CPU matrix weights/input and vector biases");
        }
    }
    auto hidden = at::relu(at::linear(inputs[4], inputs[0], inputs[1]));
    return at::linear(hidden, inputs[2], inputs[3]);
}

at::Tensor deferred_chain(std::vector<at::Tensor> const& inputs,
                          std::vector<uint8_t> const& attributes) {
    require_n(inputs, 1, "scalar chain requires one F32 input");
    if ((attributes.size() != 12 && attributes.size() != 16) || read_u32(attributes, 1) != 1 ||
        (attributes.size() == 16 && read_u32(attributes, 3) > 1)) {
        throw std::invalid_argument("scalar chain requires opcode 24, revision 1 and a length");
    }
    auto const length = read_u32(attributes, 2);
    if (length != 1 && length != 16 && length != 64) {
        throw std::invalid_argument("scalar chain length must be 1, 16 or 64");
    }
    auto const& input = inputs[0];
    if (input.scalar_type() != at::kFloat || input.dim() != 1 ||
        (input.numel() != 16 && input.numel() != 65536)) {
        throw std::invalid_argument("scalar chain requires a rank-one F32 input of length 16 or 65536");
    }

    auto output = input;
    for (uint32_t stage = 0; stage < length; ++stage) {
        output = stage % 2 == 0 ? at::add(output, 1.0 / 64.0) : at::mul(output, 63.0 / 64.0);
    }
    return output;
}

void observe_gradient(at::Tensor const& leaf, std::vector<at::Tensor>& observations) {
    auto gradient = leaf.grad();
    observations.push_back(at::full({1}, gradient.defined() ? 1.0f : 0.0f, leaf.options()));
    observations.push_back(gradient.defined() ? gradient.detach().clone().flatten()
                                              : at::zeros_like(leaf).flatten());
}

at::Tensor leaf_gradient_lifecycle(std::vector<at::Tensor> const& inputs) {
    require_n(inputs, 3, "leaf lifecycle input and two seeds");
    at::AutoGradMode record(true);
    auto leaf = inputs[0].detach().clone().set_requires_grad(true);
    torch::optim::SGD optimizer({leaf}, torch::optim::SGDOptions(1.0));
    std::vector<at::Tensor> observations;
    observations.reserve(15);
    observe_gradient(leaf, observations);
    at::square(leaf).backward(inputs[1]);
    observe_gradient(leaf, observations);
    {
        torch::NoGradGuard guard;
        leaf.add_(at::ones_like(leaf));
    }
    observe_gradient(leaf, observations);
    at::square(leaf).backward(inputs[2]);
    observe_gradient(leaf, observations);
    optimizer.zero_grad();
    observe_gradient(leaf, observations);
    at::mul(leaf, at::zeros_like(leaf)).backward(at::square(inputs[1]));
    observe_gradient(leaf, observations);
    optimizer.zero_grad();
    observe_gradient(leaf, observations);
    observations.push_back(leaf.detach().flatten());
    return at::cat(observations);
}

at::Tensor higher_order_probe(std::vector<at::Tensor> const& inputs,
                              std::vector<uint8_t> const& attributes) {
    at::AutoGradMode record(true);
    auto value = inputs.at(0).detach().set_requires_grad(true);
    auto weight = inputs.at(inputs.size() > 1 ? 1 : 0).detach().set_requires_grad(true);
    auto const mode = static_cast<HigherOrderProbe>(read_u32(attributes, 1));
    auto order = read_u32(attributes, 2);
    at::Tensor loss, root;
    switch (mode) {
    case HigherOrderProbe::ProductSquare:
        loss = at::sum(at::square(value * weight));
        root = weight;
        break;
    case HigherOrderProbe::Exp:
        loss = at::sum(at::exp(value));
        root = value;
        break;
    case HigherOrderProbe::ExpandSquare:
        loss = at::sum(at::square(value.expand(weight.sizes())));
        root = value;
        break;
    case HigherOrderProbe::UnfoldSquare:
        loss = at::sum(at::square(value.unfold(0, 3, 1)));
        root = value;
        break;
    case HigherOrderProbe::MatmulSquare:
        loss = at::sum(at::square(at::matmul(value, weight)));
        root = value;
        break;
    case HigherOrderProbe::Quotient:
        loss = at::sum(value / weight);
        root = weight;
        break;
    default:
        throw std::invalid_argument("unknown higher-order probe");
    }
    if (order == 0) {
        loss.backward();
        return root.grad();
    }
    auto first = torch::autograd::grad({loss}, {root}, {}, true, order == 2, true).at(0);
    return order == 2 ? torch::autograd::grad({at::sum(first)}, {root}, {}, true, false, true).at(0)
                      : first;
}

at::Tensor no_grad_probe(std::vector<at::Tensor> const& inputs) {
    if (inputs.size() != 2) {
        throw std::invalid_argument("no_grad probe requires two inputs");
    }
    torch::NoGradGuard guard;
    require_broadcast(inputs[0], inputs[1]);
    return at::add(inputs[0], inputs[1]);
}

at::Tensor detach_probe(std::vector<at::Tensor> const& inputs) {
    require_n(inputs, 1, "detach probe");
    return at::add(inputs[0], inputs[0].detach());
}

at::Tensor retain_probe(std::vector<at::Tensor> const& inputs,
                        std::vector<uint8_t> const& attributes) {
    require_n(inputs, 1, "retain probe");
    auto leaf = inputs[0].detach().clone();
    leaf.set_requires_grad(true);
    auto value = at::square(leaf);
    bool retain = read_u32(attributes, 1) != 0;
    if (retain) {
        value.retain_grad();
    }
    value.backward(at::ones_like(value));
    float flag = value.grad().defined() ? 1.0f : 0.0f;
    return at::scalar_tensor(flag);
}

at::Tensor unused_probe(std::vector<at::Tensor> const& inputs) {
    if (inputs.size() != 2) {
        throw std::invalid_argument("unused probe requires two inputs");
    }
    return at::mul(inputs[0], at::zeros_like(inputs[0]));
}

at::Tensor rebind_probe(std::vector<at::Tensor> const& inputs,
                        std::vector<uint8_t> const& attributes) {
    require_n(inputs, 1, "rebind probe");
    bool alias = read_u32(attributes, 1) != 0;
    auto snapshot = inputs[0].clone();
    at::Tensor live = inputs[0];
    live.add_(at::ones_like(live));
    return alias ? live : snapshot;
}

at::Tensor explicit_fusion_probe(std::vector<at::Tensor> const& inputs) {
    require_n(inputs, 2, "explicit fusion probe");
    require_broadcast(inputs[0], inputs[1]);
    return at::mul(at::add(inputs[0], inputs[1]), inputs[0]);
}

at::Tensor division_fusion_probe(std::vector<at::Tensor> const& inputs) {
    require_n(inputs, 2, "division fusion probe");
    require_broadcast(inputs[0], inputs[1]);
    return at::div(at::add(inputs[0], inputs[1]), inputs[0]);
}

at::Tensor physical_layout_probe(std::vector<at::Tensor> const& inputs,
                                 std::vector<uint8_t> const& attributes) {
    require_n(inputs, 2, "physical layout probe");
    auto right = read_u32(attributes, 1) != 0 ? at::square(inputs[1]) : inputs[1];
    auto first = at::matmul(inputs[0], right);
    auto second = at::matmul(inputs[0], right);
    return at::add(first, second);
}

at::Tensor compiled_specialization_probe(std::vector<at::Tensor> const& inputs,
                                         std::vector<uint8_t> const& attributes) {
    uint32_t const mode = read_u32(attributes, 1);
    if (mode == 3) {
        // Three distinct equal-shape operands: `(x + y) * z` with its own `z` buffer.
        require_n(inputs, 3, "three-operand compiled specialization probe");
        require_broadcast(inputs[0], inputs[1]);
        auto sum = at::add(inputs[0], inputs[1]);
        require_broadcast(sum, inputs[2]);
        return at::mul(sum, inputs[2]);
    }
    require_n(inputs, 2, "compiled specialization probe");
    require_broadcast(inputs[0], inputs[1]);
    if (mode > 2 || (mode != 0 && inputs[1].dim() < 2)) {
        throw std::invalid_argument("unknown compiled specialization operand");
    }
    // Eager LibTorch composition. multiplier is the left operand, a one-row view of the right
    // operand, or its first element; the candidate path argument has no native analogue.
    auto multiplier = mode == 0   ? inputs[0]
                      : mode == 1 ? inputs[1].narrow(0, 0, 1)
                                  : inputs[1].narrow(0, 0, 1).narrow(1, 0, 1);
    auto sum = at::add(inputs[0], inputs[1]);
    require_broadcast(sum, multiplier);
    return at::mul(sum, multiplier);
}

at::Tensor structured_probe(std::vector<at::Tensor> const& inputs,
                            std::vector<uint8_t> const& attributes) {
    auto const pattern = static_cast<StructuredPattern>(read_u32(attributes, 1));
    auto stage = read_u32(attributes, 4);
    if (is_row_producer(pattern)) {
        require_n(inputs, 2, "structured add row producer");
        auto added = at::add(inputs[0], inputs[1]);
        if (stage == 0) {
            return added;
        }
        int64_t const axis = row_axis(pattern);
        return is_softmax_row(pattern) ? at::softmax(added, axis) : at::log_softmax(added, axis);
    }
    if (pattern == StructuredPattern::ProductSum) {
        require_n(inputs, 2, "structured product sum");
        auto product = at::mul(inputs[0], inputs[1]);
        return stage == 0 ? product : at::sum(product);
    }
    if (pattern == StructuredPattern::DerivativeChain) {
        require_n(inputs, 2, "compiled derivative chain");
        auto product = at::mul(inputs[0], inputs[1]);
        return stage == 0 ? product : at::mul(product, inputs[1]);
    }
    require_n(inputs, 3, "structured epilogue");
    auto product = at::matmul(inputs[0], inputs[1]);
    if (stage == 0) {
        return product;
    }
    auto added = at::add(product, inputs[2]);
    return stage == 1 ? added : at::relu(added);
}

at::Tensor device_identity_probe(std::vector<at::Tensor> const& inputs,
                                 std::vector<uint8_t> const& attributes) {
    require_n(inputs, 1, "device identity probe");
    auto mode = read_u32(attributes, 1);
    if (mode == 0) {
        return inputs[0].to(at::Device(at::kCPU), inputs[0].scalar_type());
    }
    if (mode == 1) {
        return inputs[0];
    }
    throw std::invalid_argument("unknown device identity mode");
}

at::Tensor gradient_boundary_probe(std::vector<at::Tensor> const& inputs) {
    require_n(inputs, 1, "gradient boundary probe");
    at::AutoGradMode record(true);
    auto source = inputs[0].detach();
    source.set_requires_grad(true);
    auto squared = at::square(source);
    auto loss = at::sum(at::add(squared, source));
    loss.backward();
    return source.grad();
}

} // namespace

std::unique_ptr<StatefulRecipe> prepare_practical(std::vector<at::Tensor> const& inputs,
                                                  std::vector<uint8_t> const& attributes) {
    return std::make_unique<PreparedPractical>(inputs, attributes);
}

std::unique_ptr<StatefulRecipe> prepare_functional(std::vector<at::Tensor> const& inputs,
                                                   std::vector<uint8_t> const& attributes) {
    return std::make_unique<PreparedFunctional>(inputs, attributes);
}

at::Tensor graph_probe(std::vector<at::Tensor> const& inputs,
                       std::vector<uint8_t> const& attributes) {
    if (read_u32(attributes, 0) == 36) {
        PreparedFunctional owner(inputs, attributes);
        owner.invoke(true);
        return owner.observe();
    }
    if (read_u32(attributes, 0) == 35) {
        if (attributes.size() != 12 || read_u32(attributes, 1) != 1 ||
            read_u32(attributes, 2) > 1 || inputs.size() != 1 ||
            inputs[0].scalar_type() != at::kFloat || inputs[0].sizes() != at::IntArrayRef{17} ||
            inputs[0].requires_grad()) {
            throw std::invalid_argument(
                "CUDA transfer requires revision1, direction0/1 and untracked F32[17]");
        }
        bool const upload = read_u32(attributes, 2) == 0;
        if (inputs[0].device() != (upload ? at::Device(at::kCPU) : at::Device(at::kCUDA, 0))) {
            throw std::invalid_argument("CUDA transfer source placement differs");
        }
        return inputs[0].to(upload ? at::Device(at::kCUDA, 0) : at::Device(at::kCPU), at::kFloat,
                            false, true);
    }
    if (read_u32(attributes, 0) >= 31 && read_u32(attributes, 0) <= 34) {
        return practical_recipe(inputs, attributes);
    }
    if (read_u32(attributes, 0) == 29) {
        return memory_lifecycle_probe(inputs, attributes);
    }
    if (read_u32(attributes, 0) == 30) {
        return handoff_lifecycle_probe(inputs, attributes);
    }
    if (read_u32(attributes, 0) == 28) {
        return two_layer(inputs, attributes);
    }
    switch (static_cast<GraphProbeOpcode>(read_u32(attributes, 0))) {
    case GraphProbeOpcode::NoGrad:
        return no_grad_probe(inputs);
    case GraphProbeOpcode::Detach:
        return detach_probe(inputs);
    case GraphProbeOpcode::Retain:
        return retain_probe(inputs, attributes);
    case GraphProbeOpcode::Unused:
        return unused_probe(inputs);
    case GraphProbeOpcode::Rebind:
        return rebind_probe(inputs, attributes);
    case GraphProbeOpcode::ExplicitFusion:
        return explicit_fusion_probe(inputs);
    case GraphProbeOpcode::Optimizer:
        return optimizer_probe(inputs, attributes);
    case GraphProbeOpcode::PhysicalLayout:
        return physical_layout_probe(inputs, attributes);
    case GraphProbeOpcode::CompiledSpecialization:
        return compiled_specialization_probe(inputs, attributes);
    case GraphProbeOpcode::Structured:
        return structured_probe(inputs, attributes);
    case GraphProbeOpcode::GradientBoundary:
        return gradient_boundary_probe(inputs);
    case GraphProbeOpcode::DeviceIdentity:
        return device_identity_probe(inputs, attributes);
    case GraphProbeOpcode::HigherOrder:
        return higher_order_probe(inputs, attributes);
    case GraphProbeOpcode::Workload:
        return run_workload_recipe(inputs, attributes);
    case GraphProbeOpcode::DivisionFusion:
        return division_fusion_probe(inputs);
    case GraphProbeOpcode::LeafGradientLifecycle:
        return leaf_gradient_lifecycle(inputs);
    case GraphProbeOpcode::DeferredChain:
        return deferred_chain(inputs, attributes);
    case GraphProbeOpcode::Iteration:
        return iteration_probe(inputs, attributes);
    case GraphProbeOpcode::OwningConstruction:
        return owning_construction_probe(inputs, attributes);
    case GraphProbeOpcode::FrozenAdamW:
        return frozen_adamw_probe(inputs, attributes);
    }
    throw std::invalid_argument("unknown graph probe");
}

} // namespace recipes
