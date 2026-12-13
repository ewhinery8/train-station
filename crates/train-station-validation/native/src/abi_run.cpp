// Engine of the `reference_run` export (`abi.cpp`): mode validation, the untimed forward and
// VJP runs, and the leaf assembly they share. Failures throw; the export translates them.
#include "dtype_map.hpp"
#include "recipe_ids.hpp"
#include "recipes.hpp"
#include "reference_state.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cpu/Utils.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

/// The inputs of one untimed run and the autograd leaves behind them.
struct LeafAssembly {
    std::vector<at::Tensor> inputs;
    std::vector<at::Tensor> leaves;
    /// Input index to `leaves` slot; `SIZE_MAX` when the input takes no gradient.
    std::vector<size_t> leaf_slot;
    std::unordered_map<uint32_t, at::Tensor> leaf_by_key;
    std::unordered_map<uint32_t, size_t> leaf_index;
};

bool is_run_mode(uint32_t mode) {
    switch (mode) {
    case REFERENCE_RUN_FORWARD:
    case REFERENCE_RUN_VJP:
    case REFERENCE_RUN_FORWARD_TIMED:
    case REFERENCE_RUN_PREPARE_TRACKED:
    case REFERENCE_RUN_FORWARD_BACKWARD_TIMED:
    case REFERENCE_RUN_BACKWARD_PREPARE:
    case REFERENCE_RUN_BACKWARD_TIMED:
    case REFERENCE_RUN_RETAINED_PREPARE:
    case REFERENCE_RUN_RETAINED_TIMED:
    case REFERENCE_RUN_TIMED_OBSERVATION:
    case REFERENCE_RUN_MIXED_FLOOR_COMPLETED:
    case REFERENCE_RUN_MIXED_FLOOR_OBSERVATION:
    case REFERENCE_RUN_DIV_TRUNC_COMPLETED:
    case REFERENCE_RUN_DIV_TRUNC_OBSERVATION:
    case REFERENCE_RUN_DIV_TRUNC_ACCUMULATE:
    case REFERENCE_RUN_PREPARE_TRACKED_SEEDED:
    case REFERENCE_RUN_BACKWARD_PREPARE_SEEDED:
    case REFERENCE_RUN_RETAINED_PREPARE_SEEDED:
    case REFERENCE_RUN_FORWARD_CAPTURE:
    case REFERENCE_RUN_FORWARD_BACKWARD_CAPTURE:
    case REFERENCE_RUN_BACKWARD_CAPTURE:
    case REFERENCE_RUN_RETAINED_CAPTURE:
    case REFERENCE_RUN_FORWARD_COMPLETED:
    case REFERENCE_RUN_FORWARD_BACKWARD_COMPLETED:
    case REFERENCE_RUN_BACKWARD_COMPLETED:
    case REFERENCE_RUN_RETAINED_COMPLETED:
    case REFERENCE_RUN_PREPARE_FORWARD_TRACKED:
    case REFERENCE_RUN_STATEFUL_RESET:
    case REFERENCE_RUN_STATEFUL_INVOKE:
    case REFERENCE_RUN_STATEFUL_CAPTURE:
    case REFERENCE_RUN_STATEFUL_OBSERVE:
        return true;
    default:
        return false;
    }
}

bool is_accumulating(uint32_t mode) { return mode == REFERENCE_RUN_DIV_TRUNC_ACCUMULATE; }

bool wants_vjp(uint32_t mode) { return mode == REFERENCE_RUN_VJP || is_accumulating(mode); }

/// True when the accumulating `div_trunc` VJP cannot run on this case: another recipe or device,
/// shared leaves or storages, normalized views, or an input that is not its own contiguous root.
bool accumulation_unsupported(ReferenceCase const& prepared) {
    if (prepared.recipe_id != RecipeId::DivTrunc ||
        prepared.state->device_kind != REFERENCE_DEVICE_CPU || prepared.inputs.size() != 2) {
        return true;
    }
    if ((prepared.leaf_keys[0] != 0 && prepared.leaf_keys[0] == prepared.leaf_keys[1]) ||
        (prepared.storage_keys[0] != 0 && prepared.storage_keys[0] == prepared.storage_keys[1]) ||
        !prepared.normalized_views.empty()) {
        return true;
    }
    for (size_t i = 0; i < 2; ++i) {
        if (!prepared.inputs[i].is_contiguous() || prepared.inputs[i].storage_offset() != 0 ||
            (prepared.bases[i].defined() &&
             prepared.bases[i].sizes() != prepared.inputs[i].sizes())) {
            return true;
        }
    }
    return false;
}

void synchronize_reference(ContextState const& state) {
    if (state.device_kind == REFERENCE_DEVICE_CUDA) {
        at::detail::getCUDAHooks().deviceSynchronize(0);
    }
}

void fill_host(ReferenceResult& result) {
    result.host_bytes.clear();
    result.host_bytes.reserve(result.outputs.size());
    for (size_t i = 0; i < result.outputs.size(); ++i) {
        if (result.defined[i] == 0 || !result.outputs[i].defined()) {
            result.host_bytes.emplace_back();
            continue;
        }
        auto contiguous = result.outputs[i].resolve_conj().resolve_neg().contiguous().cpu();
        auto bytes = static_cast<size_t>(contiguous.nbytes());
        std::vector<uint8_t> storage(bytes);
        if (bytes != 0) {
            std::memcpy(storage.data(), contiguous.data_ptr(), bytes);
        }
        result.host_bytes.push_back(std::move(storage));
    }
}

int32_t publish(ReferenceResult** output, std::unique_ptr<ReferenceResult> result) {
    *output = result.release();
    return REFERENCE_OK;
}

void run_forward_timed(ReferenceCase const &prepared, ReferenceResult &result) {
  // Untimed `reference_run` already enforced the integer divisor scan for this case.
  // Skip that extra scan here so the clock is the eager op plus `data_ptr`.
  SkipDomain const skip_domain(true);
  auto produced = run_recipe_outputs(prepared.recipe_id, prepared.inputs, prepared.attributes);
  for (auto& output : produced) {
      void const* volatile fence = output.numel() != 0 ? output.data_ptr() : nullptr;
      (void)fence;
      result.outputs.push_back(std::move(output));
      result.defined.push_back(1);
  }
  result.timed = true;
  synchronize_reference(*prepared.state);
}

/// One fresh leaf per distinct `leaf_key` that takes a gradient, rooted at its storage tensor.
void create_storage_leaves(ReferenceCase const& prepared, bool vjp, LeafAssembly& assembly) {
    for (size_t i = 0; i < prepared.inputs.size(); ++i) {
        uint32_t const leaf_key = prepared.leaf_keys[i];
        bool const wants_grad = vjp && prepared.requires_grad[i] != 0;
        if (leaf_key == 0 || !wants_grad || assembly.leaf_by_key.contains(leaf_key)) {
            continue;
        }
        // The prepared base is already the storage-leaf shape. Do not infer it from a view.
        at::Tensor root = prepared.bases[i].defined() ? prepared.bases[i].detach().clone()
                                                      : prepared.inputs[i].detach().clone();
        root.set_requires_grad(true);
        assembly.leaf_index.emplace(leaf_key, assembly.leaves.size());
        assembly.leaves.push_back(root);
        assembly.leaf_by_key.emplace(leaf_key, root);
    }
}

/// The leaf of another input over the same storage as input `index`, or null.
at::Tensor const* sibling_storage_leaf(ReferenceCase const& prepared, LeafAssembly const& assembly,
                                       size_t index) {
    uint32_t const storage_key = prepared.storage_keys[index];
    for (size_t sibling = 0; sibling < prepared.inputs.size(); ++sibling) {
        uint32_t const sibling_leaf = prepared.leaf_keys[sibling];
        if (sibling_leaf != 0 && prepared.storage_keys[sibling] == storage_key &&
            assembly.leaf_by_key.contains(sibling_leaf)) {
            return &assembly.leaf_by_key.at(sibling_leaf);
        }
    }
    return nullptr;
}

/// Builds each input of the run: a view of a shared leaf, or its own detached copy.
void bind_inputs(ReferenceCase const& prepared, bool vjp, LeafAssembly& assembly) {
    for (size_t i = 0; i < prepared.inputs.size(); ++i) {
        uint32_t const leaf_key = prepared.leaf_keys[i];
        bool const wants_grad = vjp && prepared.requires_grad[i] != 0;
        auto shared =
            leaf_key != 0 ? assembly.leaf_by_key.find(leaf_key) : assembly.leaf_by_key.end();
        if (shared != assembly.leaf_by_key.end() && prepared.bases[i].defined()) {
            assembly.leaf_slot.push_back(wants_grad ? assembly.leaf_index[leaf_key] : SIZE_MAX);
            assembly.inputs.push_back(input_view(prepared, i, shared->second));
            continue;
        }
        if (!wants_grad && prepared.bases[i].defined()) {
            at::Tensor const* storage_leaf = sibling_storage_leaf(prepared, assembly, i);
            if (storage_leaf != nullptr) {
                assembly.leaf_slot.push_back(SIZE_MAX);
                assembly.inputs.push_back(input_view(prepared, i, *storage_leaf));
                continue;
            }
        }
        auto copy = prepared.inputs[i].detach().clone();
        if (wants_grad) {
            copy.set_requires_grad(true);
            assembly.leaf_slot.push_back(assembly.leaves.size());
            assembly.leaves.push_back(copy);
        } else {
            assembly.leaf_slot.push_back(SIZE_MAX);
        }
        assembly.inputs.push_back(copy);
    }
}

LeafAssembly assemble_leaves(ReferenceCase const& prepared, bool vjp) {
    LeafAssembly assembly;
    assembly.inputs.reserve(prepared.inputs.size());
    create_storage_leaves(prepared, vjp, assembly);
    bind_inputs(prepared, vjp, assembly);
    return assembly;
}

/// Gradient of every leaf for the seed in `descriptor`. The accumulating mode seeds each
/// leaf's `grad` from the following descriptors and runs `backward` instead of `grad`.
std::vector<at::Tensor> leaf_gradients(RunDescriptor const &descriptor, at::Tensor const &produced,
                                       LeafAssembly &assembly, at::Device device) {
  auto seed = tensor_from_descriptor(descriptor.seeds[0], device);
  if (!is_accumulating(descriptor.mode)) {
    return torch::autograd::grad({produced}, assembly.leaves, {seed}, false, false, true);
  }
  for (size_t i = 0; i < assembly.leaf_slot.size(); ++i) {
    size_t const slot = assembly.leaf_slot[i];
    if (slot == SIZE_MAX) {
      continue;
    }
    auto initial = tensor_from_descriptor(tensor_descriptor_at(descriptor.seeds, i + 1), at::kCPU);
    if (initial.scalar_type() != assembly.leaves[slot].scalar_type() ||
        initial.sizes() != assembly.leaves[slot].sizes()) {
      throw std::invalid_argument("initial gradient dtype or shape differs from its leaf");
    }
    assembly.leaves[slot].mutable_grad() = std::move(initial);
  }
  torch::autograd::backward({produced}, {seed});
  std::vector<at::Tensor> grads;
  for (auto const &leaf : assembly.leaves) {
    grads.push_back(leaf.grad());
  }
  return grads;
}

/// Appends one gradient per input, in input order; an input without a gradient publishes an
/// undefined entry.
void append_gradients(ReferenceCase const& prepared, RunDescriptor const& descriptor,
                      at::Tensor const& produced, LeafAssembly& assembly, ReferenceResult& result) {
    if (descriptor.struct_size < static_cast<uint32_t>(sizeof(RunDescriptor))) {
        throw std::invalid_argument("vjp run descriptor is truncated");
    }
    if (descriptor.seed_count != (is_accumulating(descriptor.mode) ? 3u : 1u) ||
        descriptor.seeds == nullptr) {
        throw std::invalid_argument("vjp seed descriptors do not match the run mode");
    }
    std::vector<at::Tensor> ordered(prepared.inputs.size());
    std::vector<uint8_t> present(prepared.inputs.size(), 0);
    if (produced.requires_grad() && !assembly.leaves.empty()) {
        std::vector<at::Tensor> grads;
        try {
            grads =
                leaf_gradients(descriptor, produced, assembly, reference_device(*prepared.state));
        } catch (std::exception const& error) {
            if (prepared.recipe_id == RecipeId::PowScalar &&
                std::string(error.what()).find("without overflow") != std::string::npos) {
                note_kind(REFERENCE_KIND_DTYPE);
                TORCH_CHECK(false, error.what());
            }
            throw;
        }
        for (size_t i = 0; i < prepared.inputs.size(); ++i) {
            size_t const slot = assembly.leaf_slot[i];
            if (slot == SIZE_MAX || slot >= grads.size() || !grads[slot].defined()) {
                continue;
            }
            // The leaf is the storage tensor, so every view of it reports that gradient.
            ordered[i] = grads[slot];
            present[i] = 1;
        }
    }
    for (size_t i = 0; i < ordered.size(); ++i) {
        result.outputs.push_back(present[i] != 0 ? ordered[i] : torch::empty({0}));
        result.defined.push_back(present[i]);
    }
}

/// Untimed forward or VJP: fresh leaves, one eager recipe run, optional gradients, host copy.
void run_eager(ReferenceCase const& prepared, RunDescriptor const& descriptor,
               ReferenceResult& result) {
    bool const vjp = wants_vjp(descriptor.mode);
    LeafAssembly assembly = assemble_leaves(prepared, vjp);
    // oneDNN's AVX2-VNNI-2 half convolution flushes BF16 subnormals, omits
    // padded zero products with nonfinite weights, and refuses backward.
    // Half GELU backward is also refused. Use native ATen for these untimed oracles.
    static bool const limited_mkldnn_half = [] {
        auto const capabilities = at::cpu::get_cpu_capabilities();
        auto const convert = capabilities.find("avx_ne_convert");
        return convert != capabilities.end() && convert->second.toBool() &&
               !capabilities.at("avx512_f").toBool();
    }();
    bool const native_half_oracle = prepared.recipe_id == RecipeId::Conv1d ||
                                    prepared.recipe_id == RecipeId::Conv2d ||
                                    prepared.recipe_id == RecipeId::Gelu;
    bool const disable_mkldnn = limited_mkldnn_half && native_half_oracle &&
                                assembly.inputs[0].is_cpu() &&
                                (assembly.inputs[0].scalar_type() == at::kHalf ||
                                 assembly.inputs[0].scalar_type() == at::kBFloat16) &&
                                at::globalContext().userEnabledMkldnn();
    auto const restore_mkldnn = c10::make_scope_exit([disable_mkldnn] {
        if (disable_mkldnn) {
            at::globalContext().setUserEnabledMkldnn(true);
        }
    });
    if (disable_mkldnn) {
        at::globalContext().setUserEnabledMkldnn(false);
    }
    auto outputs = run_recipe_outputs(prepared.recipe_id, assembly.inputs, prepared.attributes);
    for (auto const& output : outputs) {
        result.outputs.push_back(output);
        result.defined.push_back(1);
    }

    // Only the first output (the values of a paired recipe) is differentiated.
    auto const& produced = outputs[0];
    if (vjp) {
        append_gradients(prepared, descriptor, produced, assembly, result);
    }
    fill_host(result);
    synchronize_reference(*prepared.state);
}

} // namespace

int32_t run_reference(ReferenceCase* prepared_case, RunDescriptor const* descriptor,
                      ReferenceResult** output) {
    check_header(descriptor->abi_version, descriptor->struct_size, 12u);
    if (!is_run_mode(descriptor->mode)) {
        return REFERENCE_UNSUPPORTED;
    }
    if (is_accumulating(descriptor->mode) && accumulation_unsupported(*prepared_case)) {
        return REFERENCE_UNSUPPORTED;
    }
    auto result = std::make_unique<ReferenceResult>();
    result->state = prepared_case->state;
    if (descriptor->mode >= REFERENCE_RUN_STATEFUL_RESET &&
        descriptor->mode <= REFERENCE_RUN_STATEFUL_OBSERVE) {
        if (descriptor->struct_size < sizeof(RunDescriptor) || descriptor->seed_count != 0 ||
            descriptor->seeds != nullptr ||
            prepared_case->state->device_kind != REFERENCE_DEVICE_CPU ||
            prepared_case->recipe_id != RecipeId::GraphProbe) {
            throw std::invalid_argument(
                "stateful phases require exact CPU graph recipe and no outer seeds");
        }
        if (descriptor->mode == REFERENCE_RUN_STATEFUL_RESET) {
            prepared_case->stateful_ready = false;
            uint32_t opcode = 0;
            if (prepared_case->attributes.size() < 4) {
                throw std::invalid_argument("stateful graph attributes truncated");
            }
            std::memcpy(&opcode, prepared_case->attributes.data(), 4);
            if (opcode != 36) {
                prepared_case->stateful.reset();
            }
            if (opcode == 36) {
                if (!prepared_case->stateful) {
                    prepared_case->stateful = recipes::prepare_functional(
                        prepared_case->inputs, prepared_case->attributes);
                }
                prepared_case->stateful->reset();
            } else if (opcode == 26) {
                prepared_case->stateful =
                    recipes::prepare_adamw(prepared_case->inputs, prepared_case->attributes);
            } else if (opcode == 19) {
                uint32_t kind = 0;
                if (prepared_case->attributes.size() < 12) {
                    throw std::invalid_argument("stateful workload kind truncated");
                }
                std::memcpy(&kind, prepared_case->attributes.data() + 8, 4);
                prepared_case->stateful =
                    (kind == 1 || kind == 14)
                        ? prepare_mlp(prepared_case->inputs, prepared_case->attributes)
                        : prepare_workload(prepared_case->inputs, prepared_case->attributes);
            } else if (opcode == 32 || opcode == 33) {
                prepared_case->stateful =
                    recipes::prepare_practical(prepared_case->inputs, prepared_case->attributes);
            } else {
                throw ReferenceUnsupported("graph recipe has no prepared stateful owner");
            }
            prepared_case->stateful_ready = true;
        } else {
            if (!prepared_case->stateful) {
                throw std::invalid_argument("stateful invocation requires reset");
            }
            if (descriptor->mode == REFERENCE_RUN_STATEFUL_OBSERVE) {
                result->outputs.push_back(prepared_case->stateful->observe());
                result->defined.push_back(1);
                for (size_t input = 0; input < prepared_case->inputs.size(); ++input) {
                    result->outputs.emplace_back();
                    result->defined.push_back(0);
                }
                fill_host(*result);
            } else {
                if (!prepared_case->stateful_ready) {
                    throw std::invalid_argument("stateful invocation requires a fresh reset");
                }
                prepared_case->stateful_ready = false;
                prepared_case->stateful->invoke(descriptor->mode == REFERENCE_RUN_STATEFUL_CAPTURE);
                result->outputs = prepared_case->stateful->publications();
                result->defined.assign(result->outputs.size(), 1);
                result->timed = true;
            }
        }
        synchronize_reference(*prepared_case->state);
        return publish(output, std::move(result));
    }
    if (descriptor->mode == REFERENCE_RUN_TIMED_OBSERVATION ||
        descriptor->mode == REFERENCE_RUN_MIXED_FLOOR_OBSERVATION ||
        descriptor->mode == REFERENCE_RUN_DIV_TRUNC_OBSERVATION) {
        observe_prepared_timed(prepared_case, *descriptor, *result);
        return publish(output, std::move(result));
    }
    if (run_prepared_timed(prepared_case, descriptor, result.get())) {
        if (descriptor->mode >= REFERENCE_RUN_FORWARD_CAPTURE &&
            descriptor->mode <= REFERENCE_RUN_RETAINED_CAPTURE) {
            result->timed = false;
            synchronize_reference(*prepared_case->state);
            fill_host(*result);
        }
        synchronize_reference(*prepared_case->state);
        return publish(output, std::move(result));
    }
    if (descriptor->mode == REFERENCE_RUN_FORWARD_TIMED) {
        run_forward_timed(*prepared_case, *result);
        return publish(output, std::move(result));
    }
    run_eager(*prepared_case, *descriptor, *result);
    return publish(output, std::move(result));
}
