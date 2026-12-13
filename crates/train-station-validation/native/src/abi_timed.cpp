#include "recipes.hpp"
#include "reference_state.hpp"
#include "dtype_map.hpp"
#include "recipe_ids.hpp"

#include <torch/csrc/autograd/autograd.h>
#include <torch/torch.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// New row profiles preserve legacy graph recipes and clocks byte-for-byte.
bool row_profile(ReferenceCase const *prepared) {
  if (prepared->recipe_id != RecipeId::GraphProbe || prepared->attributes.size() != 20) {
    return false;
  }
  GraphProbeOpcode opcode{};
  StructuredPattern pattern{};
  std::memcpy(&opcode, prepared->attributes.data(), 4);
  std::memcpy(&pattern, prepared->attributes.data() + 4, 4);
  return opcode == GraphProbeOpcode::Structured && is_row_producer(pattern);
}
at::Tensor row_output(ReferenceCase const *prepared, std::vector<at::Tensor> const &inputs,
                      at::Tensor *projected) {
  StructuredPattern pattern{};
  uint32_t retained = 0, stage = 0;
  std::memcpy(&pattern, prepared->attributes.data() + 4, 4);
  std::memcpy(&retained, prepared->attributes.data() + 12, 4);
  std::memcpy(&stage, prepared->attributes.data() + 16, 4);
  auto added = at::add(inputs.at(0), inputs.at(1));
  int64_t axis = row_axis(pattern);
  auto row = is_softmax_row(pattern) ? at::softmax(added, axis) : at::log_softmax(added, axis);
  if (projected != nullptr && retained != 0) { *projected = added; }
  return stage == 0 ? added : row;
}

// Public-backward clocks include leaf-gradient publication.
// Other existing profiles retain their functional-gradient scope.
bool publishes_leaf_gradients(ReferenceCase const *prepared) {
    if (prepared->timed_explicit_seed) {
        return true;
    }
  // CUDA Add/Matmul clocks match the candidate's public leaf publication.
  if (prepared->state->device_kind == REFERENCE_DEVICE_CUDA) { return true; }
  if (is_training_primitive(prepared->recipe_id) || prepared->recipe_id == RecipeId::DivFloor ||
      row_profile(prepared)) {
    return true;
  }
  if (prepared->recipe_id != RecipeId::GraphProbe || prepared->attributes.size() < 8) {
    return false;
  }
  GraphProbeOpcode opcode{};
  StructuredPattern pattern{};
  std::memcpy(&opcode, prepared->attributes.data(), 4);
  std::memcpy(&pattern, prepared->attributes.data() + 4, 4);
  return opcode == GraphProbeOpcode::Structured &&
         (pattern == StructuredPattern::ProductSum ||
          pattern == StructuredPattern::DerivativeChain);
}

void clear_stored_grad(std::vector<at::Tensor> &leaves) {
  for (auto &leaf : leaves) {
    if (leaf.grad().defined()) {
      leaf.mutable_grad().reset();
    }
  }
}

#include "abi_timed_preparation.inc"

void fence(at::Tensor const &output, std::vector<at::Tensor> const &grads) {
  if (output.defined() && output.numel() != 0) {
    void const *volatile output_fence = output.data_ptr();
    (void)output_fence;
  }
  for (auto const &grad : grads) {
    if (grad.defined() && grad.numel() != 0) {
      void const *volatile grad_fence = grad.data_ptr();
      (void)grad_fence;
    }
  }
}

std::vector<at::Tensor> backward(ReferenceCase *prepared, bool retain) {
  clear_stored_grad(prepared->tracked);
  if (prepared->timed_explicit_seed || is_training_primitive(prepared->recipe_id) ||
      row_profile(prepared)) {
      torch::autograd::backward({prepared->timed_output}, {prepared->timed_seed}, retain, false,
                                prepared->tracked);
      std::vector<at::Tensor> grads;
      grads.reserve(prepared->tracked.size());
      for (auto const& leaf : prepared->tracked) {
          grads.push_back(leaf.grad());
      }
      return grads;
  }
  return torch::autograd::grad({prepared->timed_output}, prepared->tracked, {prepared->timed_seed},
                               retain, false, true);
}

// The completed owner retains actual output/gradient handles until result disposal. Slots stay
// in input order, including non-differentiable, unrequested and unused inputs.
void publish_completed(ReferenceCase* prepared, ReferenceResult* result, at::Tensor output,
                       std::vector<at::Tensor> const& grads) {
    result->outputs.clear();
    result->defined.clear();
    result->outputs.push_back(std::move(output));
    result->defined.push_back(1);
    for (size_t input = 0; input < prepared->inputs.size(); ++input) {
        size_t const slot = prepared->tracked_index[input];
        at::Tensor gradient = slot == SIZE_MAX ? at::Tensor{} : grads.at(slot);
        result->defined.push_back(gradient.defined() ? 1 : 0);
        result->outputs.push_back(std::move(gradient));
    }
    clear_stored_grad(prepared->tracked);
    result->timed = true;
}

void publish(ReferenceResult *result, at::Tensor output) {
  result->outputs.push_back(std::move(output));
  result->defined.push_back(1);
  result->timed = true;
}

}  // namespace

void clear_prepared_gradients(ReferenceCase &prepared) {
  clear_stored_grad(prepared.tracked);
}

void publish_div_trunc_backward(ReferenceCase &prepared, ReferenceResult &result) {
  if (prepared.state->device_kind != REFERENCE_DEVICE_CPU ||
      prepared.recipe_id != RecipeId::DivTrunc || prepared.inputs.size() != 2 ||
      !prepared.attributes.empty()) {
    throw ReferenceUnsupported("completed trunc backward requires CPU recipe100");
  }
  if (prepared.tracked.empty() || prepared.tracked_index.size() != 2 ||
      !prepared.timed_seed.defined()) {
    throw std::invalid_argument("completed trunc backward requires prepared tracked inputs");
  }
  if ((prepared.leaf_keys[0] != 0 && prepared.leaf_keys[0] == prepared.leaf_keys[1]) ||
      (prepared.storage_keys[0] != 0 && prepared.storage_keys[0] == prepared.storage_keys[1]) ||
      !prepared.normalized_views.empty()) {
    throw ReferenceUnsupported("completed trunc backward requires independent whole leaves");
  }
  for (size_t input = 0; input < 2; ++input) {
    if (!prepared.inputs[input].is_contiguous() || prepared.inputs[input].storage_offset() != 0 ||
        (prepared.bases[input].defined() &&
         prepared.bases[input].sizes() != prepared.inputs[input].sizes())) {
      throw ReferenceUnsupported("completed trunc backward does not support views");
    }
  }

  clear_prepared_gradients(prepared);
  auto output = forward_tracked(&prepared, true);
  torch::autograd::backward({output}, {prepared.timed_seed}, false, false, prepared.tracked);
  std::vector<at::Tensor> gradients;
  gradients.reserve(2);
  for (size_t input = 0; input < 2; ++input) {
    auto const index = prepared.tracked_index[input];
    auto gradient = index == SIZE_MAX ? prepared.inputs[input].grad()
                                      : prepared.tracked[index].grad();

    if (index != SIZE_MAX && !gradient.defined()) {
      throw std::invalid_argument("trunc backward did not publish a requested leaf gradient");
    }
    gradients.push_back(std::move(gradient));
  }
  fence(output, gradients);
  publish(&result, std::move(output));
  for (auto &gradient : gradients) {
    result.defined.push_back(gradient.defined() ? 1 : 0);
    result.outputs.push_back(std::move(gradient));
  }
}

bool run_prepared_timed(ReferenceCase *prepared, RunDescriptor const *descriptor,
                        ReferenceResult *result) {
  uint32_t mode = descriptor->mode;
  bool const seeded =
      mode >= REFERENCE_RUN_PREPARE_TRACKED_SEEDED && mode <= REFERENCE_RUN_RETAINED_PREPARE_SEEDED;
  if (seeded) {
      if (descriptor->struct_size < sizeof(RunDescriptor) || descriptor->seed_count != 1 ||
          descriptor->seeds == nullptr) {
          throw std::invalid_argument("shared preparation requires exactly one typed cotangent");
      }
      prepared->explicit_seed = tensor_from_descriptor(tensor_descriptor_at(descriptor->seeds, 0),
                                                       reference_device(*prepared->state));
      switch (mode) {
      case REFERENCE_RUN_PREPARE_TRACKED_SEEDED:
          mode = REFERENCE_RUN_PREPARE_TRACKED;
          break;
      case REFERENCE_RUN_BACKWARD_PREPARE_SEEDED:
          mode = REFERENCE_RUN_BACKWARD_PREPARE;
          break;
      case REFERENCE_RUN_RETAINED_PREPARE_SEEDED:
          mode = REFERENCE_RUN_RETAINED_PREPARE;
          break;
      }
  } else if (mode == REFERENCE_RUN_PREPARE_TRACKED || mode == REFERENCE_RUN_BACKWARD_PREPARE ||
             mode == REFERENCE_RUN_RETAINED_PREPARE) {
      prepared->explicit_seed = at::Tensor{};
  }
  bool const completed_capture =
      mode >= REFERENCE_RUN_FORWARD_CAPTURE && mode <= REFERENCE_RUN_RETAINED_COMPLETED;
  if (completed_capture) {
      if (descriptor->struct_size < sizeof(RunDescriptor) || descriptor->seed_count != 0 ||
          descriptor->seeds != nullptr) {
          throw std::invalid_argument("completed prepared invocation consumes no seed descriptors");
      }
      switch (mode) {
      case REFERENCE_RUN_FORWARD_CAPTURE:
      case REFERENCE_RUN_FORWARD_COMPLETED:
          mode = REFERENCE_RUN_FORWARD_TIMED;
          break;
      case REFERENCE_RUN_FORWARD_BACKWARD_CAPTURE:
      case REFERENCE_RUN_FORWARD_BACKWARD_COMPLETED:
          mode = REFERENCE_RUN_FORWARD_BACKWARD_TIMED;
          break;
      case REFERENCE_RUN_BACKWARD_CAPTURE:
      case REFERENCE_RUN_BACKWARD_COMPLETED:
          mode = REFERENCE_RUN_BACKWARD_TIMED;
          break;
      case REFERENCE_RUN_RETAINED_CAPTURE:
      case REFERENCE_RUN_RETAINED_COMPLETED:
          mode = REFERENCE_RUN_RETAINED_TIMED;
          break;
      }
  }
  if (mode == REFERENCE_RUN_PREPARE_FORWARD_TRACKED) {
      if (descriptor->struct_size < sizeof(RunDescriptor) || descriptor->seed_count != 0 ||
          descriptor->seeds != nullptr) {
          throw std::invalid_argument("tracked forward preparation consumes no cotangent");
      }
      cache_leaves(prepared);
      return true;
  }
  if (mode == REFERENCE_RUN_DIV_TRUNC_COMPLETED) {
    if (descriptor->struct_size < sizeof(RunDescriptor) || descriptor->seed_count != 0 ||
        descriptor->seeds != nullptr) {
      throw std::invalid_argument("completed trunc backward requires no seed descriptors");
    }
    publish_div_trunc_backward(*prepared, *result);
    clear_prepared_gradients(*prepared);
    return true;
  }
  bool const completed = mode == REFERENCE_RUN_MIXED_FLOOR_COMPLETED;
  if (completed) {
    if (descriptor->struct_size < sizeof(RunDescriptor) || descriptor->seed_count != 0 ||
        descriptor->seeds != nullptr || prepared->state->device_kind != REFERENCE_DEVICE_CPU ||
        (prepared->recipe_id != RecipeId::DivFloor &&
         prepared->recipe_id != RecipeId::Remainder) ||
        prepared->inputs.size() != 2 || prepared->tracked.empty() || prepared->tracked.size() > 2 ||
        !prepared->timed_seed.defined()) {
      throw std::invalid_argument("completed floor clock requires prepared mixed CPU inputs");
    }
    auto const left = prepared->inputs[0].scalar_type();
    auto const right = prepared->inputs[1].scalar_type();
    auto const integer = [](at::ScalarType type) { return type == at::kInt || type == at::kLong; };
    auto const half = [](at::ScalarType type) { return type == at::kHalf || type == at::kBFloat16; };
    auto const floating = [&half](at::ScalarType type) {
      return type == at::kFloat || type == at::kDouble || half(type);
    };
    if (prepared->recipe_id == RecipeId::Remainder && !half(left) && !half(right)) {
      // Recipe 120 completes only half rows; the F32/F64/integer remainder clocks keep their path.
      throw ReferenceUnsupported("completed remainder clock requires a half operand");
    }
    if (half(left) || half(right)) {
      // A half pair publishes every requested leaf gradient at that leaf's own dtype.
      for (auto const &leaf : prepared->tracked) {
        if (!floating(leaf.scalar_type())) {
          throw ReferenceUnsupported("completed half floor clock tracks only floating leaves");
        }
      }
    } else {
      if (prepared->tracked.size() != 1) {
        throw std::invalid_argument("completed floor clock requires prepared mixed CPU inputs");
      }
      if (!((integer(left) && floating(right)) || (floating(left) && integer(right)))) {
        throw ReferenceUnsupported("completed floor clock requires an integer/floating pair");
      }
    }
    mode = REFERENCE_RUN_FORWARD_BACKWARD_TIMED;
  }
  if (mode == REFERENCE_RUN_FORWARD_TIMED && completed_capture && !row_profile(prepared)) {
      SkipDomain skip(true);
      auto inputs = prepared->tracked.empty() ? prepared->inputs : tracked_inputs(prepared);
      auto outputs = run_recipe_outputs(prepared->recipe_id, inputs, prepared->attributes);
      for (auto& output : outputs) {
          fence(output, {});
          publish(result, std::move(output));
      }
      for (size_t input = 0; input < prepared->inputs.size(); ++input) {
          result->outputs.emplace_back();
          result->defined.push_back(0);
      }
      return true;
  }
  if (mode == REFERENCE_RUN_FORWARD_TIMED && row_profile(prepared)) {
    SkipDomain skip(true);
    at::Tensor projected;
    auto output = completed_capture && !prepared->tracked.empty()
                      ? forward_tracked(prepared, true, &projected)
                      : row_output(prepared, prepared->inputs, &projected);
    fence(output, {projected});
    if (projected.defined() && !completed_capture) {
        result->outputs.push_back(std::move(projected));
        result->defined.push_back(1);
    }
    publish(result, std::move(output));
    if (completed_capture) {
        for (size_t input = 0; input < prepared->inputs.size(); ++input) {
            result->outputs.emplace_back();
            result->defined.push_back(0);
        }
    }
    return true;
  }
  if (mode == REFERENCE_RUN_PREPARE_TRACKED) {
    cache_leaves(prepared);
    torch::NoGradGuard guard;
    auto output = forward_tracked(prepared, false);
    seed_from_shape(prepared, output, *descriptor);
    publish(result, output);
    result->timed = false;
    return true;
  }
  if (mode == REFERENCE_RUN_BACKWARD_PREPARE || mode == REFERENCE_RUN_RETAINED_PREPARE) {
    cache_leaves(prepared);
    at::Tensor projected;
    auto output = row_profile(prepared) ? forward_tracked(prepared, false, &projected)
                                        : forward_tracked(prepared, false);
    if (row_profile(prepared)) { prepared->timed_projected = std::move(projected); }
    seed_from_shape(prepared, output, *descriptor);
    prepared->timed_output = output;
    publish(result, output);
    result->timed = false;
    return true;
  }
  if (mode == REFERENCE_RUN_FORWARD_BACKWARD_TIMED) {
    clear_stored_grad(prepared->tracked);
    at::Tensor projected;
    auto output = forward_tracked(prepared, true, &projected);
    // A completed clock publishes leaf gradients for recipe 120 as it does for recipe 121.
    bool const published = completed || publishes_leaf_gradients(prepared);
    std::vector<at::Tensor> grads;
    if (published) {
      torch::autograd::backward({output}, {prepared->timed_seed}, false, false,
                                prepared->tracked);
      grads.reserve(prepared->tracked.size());
      for (auto const &leaf : prepared->tracked) {
        auto grad = leaf.grad();
        if (!grad.defined() && !completed_capture) {
            throw std::invalid_argument(
                "structured backward did not publish a requested leaf gradient");
        }
        grads.push_back(std::move(grad));
      }
    } else {
      grads = torch::autograd::grad({output}, prepared->tracked,
                                    {prepared->timed_seed}, false, false, true);
    }
    fence(output, grads);
    if (completed_capture) {
        publish_completed(prepared, result, std::move(output), grads);
        return true;
    }
    if (projected.defined()) { result->outputs.push_back(std::move(projected)); result->defined.push_back(1); }
    publish(result, output);
    if (published) {
      for (auto &grad : grads) {
        result->outputs.push_back(std::move(grad));
        result->defined.push_back(1);
      }
    }
    if (completed || prepared->timed_explicit_seed) {
        // Returned handles own every fenced gradient before the prepared leaf owner retires.
        clear_stored_grad(prepared->tracked);
    }
    return true;
  }
  if (mode == REFERENCE_RUN_BACKWARD_TIMED) {
    auto grads = backward(prepared, false);
    fence(prepared->timed_output, grads);
    if (completed_capture) {
        publish_completed(prepared, result, prepared->timed_output, grads);
        return true;
    }
    if (prepared->timed_explicit_seed || is_training_primitive(prepared->recipe_id) ||
        row_profile(prepared)) {
        for (auto& grad : grads) {
            result->defined.push_back(grad.defined() ? 1 : 0);
            result->outputs.push_back(std::move(grad));
        }
        result->timed = true;
    } else {
        publish(result, prepared->timed_output);
    }
    return true;
  }
  if (mode == REFERENCE_RUN_RETAINED_TIMED) {
    auto grads = backward(prepared, true);
    fence(prepared->timed_output, grads);
    if (completed_capture) {
        publish_completed(prepared, result, prepared->timed_output, grads);
        return true;
    }
    if (prepared->timed_explicit_seed || is_training_primitive(prepared->recipe_id) ||
        row_profile(prepared)) {
        for (auto& grad : grads) {
            result->defined.push_back(grad.defined() ? 1 : 0);
            result->outputs.push_back(std::move(grad));
        }
        result->timed = true;
    } else {
        publish(result, prepared->timed_output);
    }
    return true;
  }
  return false;
}
