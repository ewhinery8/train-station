#pragma once

#include "recipe_ids.hpp"
#include "recipes.hpp"
#include "stateful.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

struct ContextState {
    uint32_t thread_count = 1;
    uint32_t device_kind = REFERENCE_DEVICE_CPU;
};

inline at::Device reference_device(ContextState const& state) {
    return state.device_kind == REFERENCE_DEVICE_CUDA ? at::Device(at::kCUDA, 0)
                                                      : at::Device(at::kCPU);
}

// Complete the C header's opaque types at global scope so FFI names match.
struct ReferenceContext {
    std::shared_ptr<ContextState> state;
};

/// A normalized positive-stride view followed by reversals, preserving its root VJP.
struct NormalizedView {
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    std::vector<int64_t> reversed;
    int64_t offset;
};

struct ReferenceCase {
  std::shared_ptr<ContextState> state;
  RecipeId recipe_id{};
  std::vector<at::Tensor> inputs;
  /// Shared storage blob per input (undefined when the input has no storage key).
  std::vector<at::Tensor> bases;
  std::vector<uint8_t> attributes;
  std::vector<uint8_t> requires_grad;
  std::vector<uint32_t> storage_keys;
  std::vector<uint32_t> leaf_keys;
  /// Only negative-stride inputs need an owned normalized mapping.
  std::unordered_map<size_t, NormalizedView> normalized_views;
  /// Explicit Expand recipes retain their single reduction adjoint.
  std::vector<size_t> expanded_inputs;
  /// Persistent tracked leaves for timed VJP. Built outside the clock.
  std::vector<at::Tensor> tracked;
  /// Input index → `tracked` slot. `SIZE_MAX` when that input is not a leaf.
  std::vector<size_t> tracked_index;
  /// Exact input geometry equals its resolved tracked root. Cached outside the clock.
  std::vector<uint8_t> tracked_identity;
  at::Tensor explicit_seed;
  at::Tensor timed_seed;
  bool timed_explicit_seed = false;
  at::Tensor timed_output;
  // New projected row backward owners keep the additional public primal alive.
  at::Tensor timed_projected;
  std::unique_ptr<StatefulRecipe> stateful;
  bool stateful_ready = false;
};

struct ReferenceResult {
    std::shared_ptr<ContextState> state;
    std::vector<at::Tensor> outputs;
    std::vector<uint8_t> defined;
    std::vector<std::vector<uint8_t>> host_bytes;
    bool timed = false;
};

/// Engine of `reference_run` after its pointer checks: runs `descriptor`'s mode on `prepared_case`
/// and stores the result in `*output`. Returns the status; failures throw for the export to
/// translate.
int32_t run_reference(ReferenceCase* prepared_case, RunDescriptor const* descriptor,
                      ReferenceResult** output);

/// Handles prepare and timed VJP modes. Forward and untimed VJP return false.
bool run_prepared_timed(ReferenceCase* prepared, RunDescriptor const* descriptor,
                        ReferenceResult* result);

void observe_prepared_timed(ReferenceCase* prepared, RunDescriptor const& descriptor,
                            ReferenceResult& result);

/// Shared recipe100 public publication; the caller owns result and leaf retirement.
void publish_div_trunc_backward(ReferenceCase& prepared, ReferenceResult& result);
void clear_prepared_gradients(ReferenceCase& prepared);

/// Rejects a descriptor header whose ABI version is not `REFERENCE_ABI_VERSION` or whose
/// `struct_size` is smaller than the `expected` prefix.
void check_header(uint32_t abi, uint32_t size, uint32_t expected);

/// Copies a descriptor into a fresh tensor on `device`, resolving negative strides.
at::Tensor tensor_from_descriptor(TensorDescriptor const &descriptor, at::Device device);
TensorDescriptor const& tensor_descriptor_at(TensorDescriptor const* descriptors, size_t index);

/// Views a descriptor over the storage shared by its `storage_key`, creating it on first use.
at::Tensor view_from_shared(TensorDescriptor const& descriptor,
                            std::unordered_map<uint32_t, at::Tensor>& storages, at::Device device);

/// Disables the content-domain scans of this thread while it lives, when `enabled`.
struct SkipDomain {
    bool enabled;
    explicit SkipDomain(bool enabled) : enabled(enabled) {
        if (enabled) {
            set_skip_domain(true);
        }
    }
    ~SkipDomain() {
        if (enabled) {
            set_skip_domain(false);
        }
    }
};

void remember_normalized_view(ReferenceCase& prepared, size_t index,
                              TensorDescriptor const& descriptor);
at::Tensor input_view(ReferenceCase const& prepared, size_t index, at::Tensor const& root);
