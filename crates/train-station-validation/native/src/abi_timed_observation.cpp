#include "recipe_ids.hpp"
#include "reference_state.hpp"
#include "dtype_map.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

void append_integer(std::vector<uint8_t> &bytes, uint64_t value, size_t width) {
  for (size_t index = 0; index < width; ++index) {
    bytes.push_back(static_cast<uint8_t>(value >> (index * 8)));
  }
}

void snapshot_tensor(std::vector<uint8_t> &bytes, at::Tensor const &tensor) {
  if (!tensor.defined()) {
    append_integer(bytes, 0, 8);
    append_integer(bytes, 0, 8);
    return;
  }
  append_integer(bytes, dtype_code(tensor.scalar_type()), 4);
  append_integer(bytes, static_cast<uint64_t>(tensor.dim()), 4);
  for (auto extent : tensor.sizes()) {
    append_integer(bytes, static_cast<uint64_t>(extent), 8);
  }
  auto contiguous = tensor.resolve_conj().resolve_neg().contiguous();
  auto const count = static_cast<size_t>(contiguous.nbytes());
  append_integer(bytes, count, 8);
  if (count != 0) {
    auto const *begin = static_cast<uint8_t const *>(contiguous.const_data_ptr());
    bytes.insert(bytes.end(), begin, begin + count);
  }
}

using StorageWitness = std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>>;

uint32_t live_storage(std::vector<StorageWitness> const &witnesses) {
  uint32_t mask = 0;
  for (size_t index = 0; index < witnesses.size(); ++index) {
    if (witnesses[index].has_value() && !witnesses[index]->expired()) {
      mask |= uint32_t{1} << index;
    }
  }
  return mask;
}

uint32_t leaf_slots(ReferenceCase const &prepared) {
  uint32_t mask = 0;
  for (size_t input = 0; input < prepared.inputs.size(); ++input) {
    auto const index = prepared.tracked_index[input];
    auto const &leaf = index == SIZE_MAX ? prepared.inputs[input] : prepared.tracked[index];
    if (leaf.grad().defined()) {
      mask |= uint32_t{1} << input;
    }
  }
  return mask;
}

}  // namespace

void observe_prepared_timed(ReferenceCase *prepared, RunDescriptor const &descriptor,
                            ReferenceResult &result) {
  bool const trunc = descriptor.mode == REFERENCE_RUN_DIV_TRUNC_OBSERVATION;
  bool const mixed_floor = descriptor.mode == REFERENCE_RUN_MIXED_FLOOR_OBSERVATION;
  // Recipe 120 (half remainder) publishes leaf gradients only in the completed floor mode.
  bool const recipe_matches = trunc ? prepared->recipe_id == RecipeId::DivTrunc
      : prepared->recipe_id == RecipeId::DivFloor ||
            (prepared->recipe_id == RecipeId::Remainder && mixed_floor);
  if (prepared->state->device_kind != REFERENCE_DEVICE_CPU || !recipe_matches) {
    throw ReferenceUnsupported("timed observation requires the matching CPU division recipe");
  }
  if (descriptor.struct_size < sizeof(RunDescriptor) || descriptor.seed_count > 1 ||
      descriptor.seeds != nullptr || prepared->inputs.size() != 2 ||
      prepared->tracked.empty() || prepared->tracked_index.size() != 2 ||
      !prepared->timed_seed.defined()) {
    throw std::invalid_argument("timed observation requires prepared tracked inputs and no seeds");
  }
  auto actual = std::make_unique<ReferenceResult>();
  actual->state = prepared->state;
  RunDescriptor timed = descriptor;
  timed.mode = mixed_floor
      ? REFERENCE_RUN_MIXED_FLOOR_COMPLETED : REFERENCE_RUN_FORWARD_BACKWARD_TIMED;
  timed.seed_count = 0;
  if (trunc) {
    publish_div_trunc_backward(*prepared, *actual);
  } else {
    run_prepared_timed(prepared, &timed, actual.get());
  }

  std::vector<StorageWitness> witnesses;
  std::vector<at::Tensor> aliases;
  std::vector<uint8_t> snapshots;
  for (size_t slot = 0; slot < 3; ++slot) {
    size_t const index = slot == 0 ? 0 : prepared->tracked_index[slot - 1];
    auto const &tensor = trunc ? actual->outputs.at(slot) : slot == 0 ? actual->outputs.at(0)
        : index == SIZE_MAX ? at::Tensor() : actual->outputs.at(index + 1);
    snapshot_tensor(snapshots, tensor);
    if (tensor.defined()) {
      witnesses.emplace_back(tensor.storage().getWeakStorageImpl());
      if (descriptor.seed_count != 0) {
        // Alias an exported tensor, not its copied diagnostic payload.
        aliases.push_back(tensor);
      }
    } else {
      witnesses.emplace_back(std::nullopt);
    }
  }
  uint32_t const leaf_before = leaf_slots(*prepared);
  uint32_t const before = live_storage(witnesses);
  actual.reset();
  uint32_t const after_result = live_storage(witnesses);
  if (trunc) {
    clear_prepared_gradients(*prepared);
  }
  uint32_t const after_leaf = live_storage(witnesses);
  aliases.clear();
  uint32_t const after_alias = live_storage(witnesses);
  uint32_t const leaf_after = leaf_slots(*prepared);

  // Reuse the host-byte owner; ordinary result layout and allocations stay unchanged.
  result.host_bytes.emplace_back();
  auto &bytes = result.host_bytes.back();
  for (uint32_t value : {trunc ? 2u : 1u, descriptor.seed_count, 2u, leaf_before, before,
                         after_result, after_alias, leaf_after}) {
    append_integer(bytes, value, 4);
  }
  if (trunc) {
    append_integer(bytes, after_leaf, 4);
  }
  bytes.insert(bytes.end(), snapshots.begin(), snapshots.end());
}
