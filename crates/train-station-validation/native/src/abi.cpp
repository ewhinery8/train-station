#include "train_station_reference.h"
#include "dtype_map.hpp"
#include "recipe_ids.hpp"
#include "recipes.hpp"
#include "reference_state.hpp"

#include <c10/util/Exception.h>
#include <ATen/Context.h>
#include <torch/torch.h>

#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void write_error(ErrorBuffer *error, char const *message) {
  if (error == nullptr) {
    return;
  }
  uint64_t needed = std::strlen(message);
  error->required = needed;
  error->written = 0;
  error->kind = take_kind();
  if (error->bytes == nullptr || error->capacity == 0) {
    return;
  }
  uint64_t copied_bytes = needed < error->capacity ? needed : error->capacity;
  std::memcpy(error->bytes, message, static_cast<size_t>(copied_bytes));
  error->written = copied_bytes;
}

void clear_error(ErrorBuffer *error) {
  if (error == nullptr) {
    return;
  }
  error->written = 0;
  error->required = 0;
  error->kind = REFERENCE_KIND_UNSET;
}

int32_t translate(ErrorBuffer *error) noexcept {
  try {
    throw;
  } catch (c10::Error const &err) {
    write_error(error, err.what());
    return REFERENCE_EXCEPTION;
  } catch (std::bad_alloc const &err) {
    note_kind(REFERENCE_KIND_ALLOCATION);
    write_error(error, err.what());
    return REFERENCE_EXCEPTION;
  } catch (ReferenceUnsupported const &err) {
    write_error(error, err.what());
    return REFERENCE_UNSUPPORTED;
  } catch (std::exception const &err) {
    write_error(error, err.what());
    return REFERENCE_INVALID;
  } catch (...) {
    write_error(error, "unknown native exception");
    return REFERENCE_EXCEPTION;
  }
}

/// Descriptor prefix before the optional storage/leaf keys; older sized descriptors still import.
constexpr uint32_t kKeyedPrefix =
    static_cast<uint32_t>(offsetof(TensorDescriptor, requires_grad) + sizeof(uint32_t));

int32_t copy_out(uint8_t *destination, uint64_t capacity, uint64_t *required, uint8_t const *src,
                 uint64_t size, ErrorBuffer *error) {
  if (required == nullptr) {
    write_error(error, "required pointer is null");
    return REFERENCE_INVALID;
  }
  *required = size;
  if (destination == nullptr || capacity == 0) {
    return REFERENCE_OK;
  }
  if (capacity < size) {
    write_error(error, "export destination too small");
    return REFERENCE_INVALID;
  }
  if (size != 0) {
    std::memcpy(destination, src, static_cast<size_t>(size));
  }
  return REFERENCE_OK;
}

/// CUDA graph probes use resident eager composition or an explicit terminal transfer.
bool cuda_graph_probe(CaseDescriptor const& descriptor) {
    if (static_cast<RecipeId>(descriptor.recipe_id) != RecipeId::GraphProbe ||
        descriptor.attributes == nullptr || descriptor.attributes_bytes < 8) {
        return false;
    }
    GraphProbeOpcode opcode{};
    std::memcpy(&opcode, descriptor.attributes, sizeof(opcode));
    if (opcode == GraphProbeOpcode::CompiledSpecialization) {
        return true;
    }
    return static_cast<uint32_t>(opcode) == 35 && descriptor.attributes_bytes == 12;
}

bool cuda_upload_probe(CaseDescriptor const& descriptor) {
    if (static_cast<RecipeId>(descriptor.recipe_id) != RecipeId::GraphProbe ||
        descriptor.attributes == nullptr || descriptor.attributes_bytes != 12) {
        return false;
    }
    uint32_t words[3];
    std::memcpy(words, descriptor.attributes, sizeof(words));
    return words[0] == 35 && words[1] == 1 && words[2] == 0;
}

}  // namespace

extern "C" {

int32_t reference_create(const ConfigurationDescriptor *configuration, ReferenceContext **output,
                         ErrorBuffer *error) noexcept {
  clear_error(error);
  if (output != nullptr) {
    *output = nullptr;
  }
  try {
    if (configuration == nullptr || output == nullptr) {
      throw std::invalid_argument("create pointers");
    }
    check_header(configuration->abi_version, configuration->struct_size,
                 static_cast<uint32_t>(sizeof(ConfigurationDescriptor)));
    if (configuration->device_kind != REFERENCE_DEVICE_CPU &&
        configuration->device_kind != REFERENCE_DEVICE_CUDA) {
      return REFERENCE_UNSUPPORTED;
    }
    if (configuration->device_kind == REFERENCE_DEVICE_CUDA) {
      if (!at::hasCUDA()) { return REFERENCE_UNSUPPORTED; }
      at::globalContext().setAllowTF32CuBLAS(false);
    }
    if (configuration->thread_count == 0) {
      throw std::invalid_argument("thread_count");
    }
    auto context = std::make_unique<ReferenceContext>();
    context->state = std::make_shared<ContextState>(
        ContextState{configuration->thread_count, configuration->device_kind});
    at::set_num_threads(static_cast<int>(configuration->thread_count));
    *output = context.release();
    return REFERENCE_OK;
  } catch (...) {
    return translate(error);
  }
}

int32_t reference_prepare(ReferenceContext *context, const CaseDescriptor *descriptor,
                          ReferenceCase **output, ErrorBuffer *error) noexcept {
  clear_error(error);
  if (output != nullptr) {
    *output = nullptr;
  }
  try {
    if (context == nullptr || descriptor == nullptr || output == nullptr) {
      throw std::invalid_argument("prepare pointers");
    }
    check_header(descriptor->abi_version, descriptor->struct_size,
                 static_cast<uint32_t>(sizeof(CaseDescriptor)));
    auto prepared = std::make_unique<ReferenceCase>();
    prepared->state = context->state;
    prepared->recipe_id = static_cast<RecipeId>(descriptor->recipe_id);
    // CUDA recipes: add (1), mul (2), matmul (6) and the compiled `(x + y) * z` graph probe
    // (recipe 36, opcode 9, whose attributes are `[9, mode, path]`).
    if (context->state->device_kind == REFERENCE_DEVICE_CUDA &&
        prepared->recipe_id != RecipeId::Add && prepared->recipe_id != RecipeId::Mul &&
        prepared->recipe_id != RecipeId::Matmul && !cuda_graph_probe(*descriptor)) {
        return REFERENCE_UNSUPPORTED;
    }
    if (prepared->recipe_id == RecipeId::GraphProbe && descriptor->attributes != nullptr &&
        descriptor->attributes_bytes == 12) {
        uint32_t opcode;
        std::memcpy(&opcode, descriptor->attributes, sizeof(opcode));
        if (opcode == 35 && context->state->device_kind != REFERENCE_DEVICE_CUDA) {
            return REFERENCE_UNSUPPORTED;
        }
    }
    if (descriptor->attributes_bytes != 0 && descriptor->attributes == nullptr) {
        throw std::invalid_argument("attributes pointer");
    }
    prepared->attributes.assign(descriptor->attributes,
                                descriptor->attributes + descriptor->attributes_bytes);
    prepared->inputs.reserve(descriptor->input_count);
    prepared->requires_grad.reserve(descriptor->input_count);
    prepared->storage_keys.reserve(descriptor->input_count);
    prepared->leaf_keys.reserve(descriptor->input_count);
    std::unordered_map<uint32_t, at::Tensor> storages;
    for (uint32_t i = 0; i < descriptor->input_count; ++i) {
        auto const& input = tensor_descriptor_at(descriptor->inputs, i);
        if (context->state->device_kind == REFERENCE_DEVICE_CUDA &&
            input.dtype != REFERENCE_DTYPE_F32) {
            return REFERENCE_UNSUPPORTED;
        }
        remember_normalized_view(*prepared, i, input);
        bool const upload = cuda_upload_probe(*descriptor);
        auto const source_device =
            upload ? at::Device(at::kCPU) : reference_device(*context->state);
        prepared->inputs.push_back(view_from_shared(input, storages, source_device));
        bool const keyed =
            input.struct_size >= static_cast<uint32_t>(offsetof(TensorDescriptor, view_kind));
        uint32_t const storage_key = keyed ? input.storage_key : 0;
        prepared->requires_grad.push_back(input.struct_size >= kKeyedPrefix &&
                                          input.requires_grad != 0);
        prepared->storage_keys.push_back(storage_key);
        prepared->leaf_keys.push_back(keyed ? input.leaf_key : 0);
        auto base = storage_key != 0 ? storages.find(storage_key) : storages.end();
        prepared->bases.push_back(base != storages.end() ? base->second : at::Tensor());
    }
    *output = prepared.release();
    return REFERENCE_OK;
  } catch (...) {
    return translate(error);
  }
}

int32_t reference_run(ReferenceCase *prepared_case, const RunDescriptor *descriptor,
                      ReferenceResult **output, ErrorBuffer *error) noexcept {
  clear_error(error);
  if (output != nullptr) {
    *output = nullptr;
  }
  try {
    if (prepared_case == nullptr || descriptor == nullptr || output == nullptr) {
      throw std::invalid_argument("run pointers");
    }
    return run_reference(prepared_case, descriptor, output);
  } catch (...) {
    return translate(error);
  }
}

int32_t reference_export(const ReferenceResult *result, uint32_t ordinal, uint32_t part,
                         uint8_t *destination, uint64_t capacity, uint64_t *required,
                         ErrorBuffer *error) noexcept {
  clear_error(error);
  try {
    if (result == nullptr) {
      throw std::invalid_argument("export result");
    }
    if (part == REFERENCE_PART_TIMED_OBSERVATION) {
      if (ordinal != 0 || !result->outputs.empty() || result->host_bytes.size() != 1) {
        throw std::invalid_argument("result has no timed observation at this ordinal");
      }
      auto const &bytes = result->host_bytes[0];
      return copy_out(destination, capacity, required, bytes.data(), bytes.size(), error);
    }
    if (ordinal >= result->outputs.size()) {
      throw std::invalid_argument("export ordinal");
    }
    if (part == REFERENCE_PART_VALUES) {
      if (result->timed) {
        throw std::invalid_argument("timed result has no host values");
      }
      auto const &bytes = result->host_bytes[ordinal];
      return copy_out(destination, capacity, required, bytes.data(), bytes.size(), error);
    }
    if (part != REFERENCE_PART_METADATA) {
      throw std::invalid_argument("unknown export part");
    }
    auto const &tensor = result->outputs[ordinal];
    if (result->defined[ordinal] == 0) {
      std::vector<uint8_t> meta(8, 0);
      return copy_out(destination, capacity, required, meta.data(), meta.size(), error);
    }
    std::vector<uint8_t> meta(8 + static_cast<size_t>(tensor.dim()) * 8);
    uint32_t const dtype = dtype_code(tensor.scalar_type());
    uint32_t rank = static_cast<uint32_t>(tensor.dim());
    std::memcpy(meta.data(), &dtype, 4);
    std::memcpy(meta.data() + 4, &rank, 4);
    for (int64_t i = 0; i < tensor.dim(); ++i) {
      uint64_t dim = static_cast<uint64_t>(tensor.size(i));
      std::memcpy(meta.data() + 8 + static_cast<size_t>(i) * 8, &dim, 8);
    }
    return copy_out(destination, capacity, required, meta.data(), meta.size(), error);
  } catch (...) {
    return translate(error);
  }
}

void reference_destroy_result(ReferenceResult *result) noexcept { delete result; }

void reference_destroy_case(ReferenceCase *prepared_case) noexcept { delete prepared_case; }
void reference_destroy_context(ReferenceContext *context) noexcept { delete context; }

}  // extern "C"
