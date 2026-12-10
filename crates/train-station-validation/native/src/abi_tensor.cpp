#include "reference_state.hpp"
#include "dtype_map.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

void check_header(uint32_t abi, uint32_t size, uint32_t expected) {
  if (abi != REFERENCE_ABI_VERSION) {
    throw std::invalid_argument("unsupported ABI version");
  }
  if (size < expected) {
    throw std::invalid_argument("descriptor struct_size too small");
  }
}

namespace detail {

constexpr uint32_t kMaxRank = 17;
constexpr uint32_t kTensorPrefix = static_cast<uint32_t>(offsetof(TensorDescriptor, view_kind));

uint32_t view_kind(TensorDescriptor const& descriptor) {
    auto const present =
        descriptor.struct_size >= offsetof(TensorDescriptor, view_kind) + sizeof(uint32_t);
    auto const kind = present ? descriptor.view_kind : REFERENCE_VIEW_AS_STRIDED;
    if (kind != REFERENCE_VIEW_AS_STRIDED && kind != REFERENCE_VIEW_EXPAND) {
        throw std::invalid_argument("unknown tensor view kind");
    }
    return kind;
}

struct Geometry {
  int64_t width;
  at::TensorOptions options;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
  int64_t offset;
  bool negative;
};

Geometry geometry_of(TensorDescriptor const &descriptor) {
    check_header(descriptor.abi_version, descriptor.struct_size, kTensorPrefix);
    view_kind(descriptor);
    if (descriptor.rank > kMaxRank) {
        throw std::invalid_argument("rank exceeds limit");
    }
  if (descriptor.shape == nullptr || descriptor.byte_strides == nullptr) {
    throw std::invalid_argument("shape and strides required");
  }
  auto const info = dtype_info(descriptor.dtype);
  int64_t const width = info.width;
  at::ScalarType const type = info.type;
  Geometry geometry{width,
                    torch::TensorOptions().dtype(type).device(torch::kCPU),
                    std::vector<int64_t>(descriptor.shape, descriptor.shape + descriptor.rank),
                    std::vector<int64_t>(descriptor.rank),
                    0,
                    false};
  for (uint32_t i = 0; i < descriptor.rank; ++i) {
    if (descriptor.byte_strides[i] % width != 0) {
      throw std::invalid_argument("byte stride is not an element multiple");
    }
    geometry.strides[i] = descriptor.byte_strides[i] / width;
    geometry.negative |= geometry.strides[i] < 0;
  }
  if (descriptor.byte_offset % static_cast<uint64_t>(width) != 0) {
    throw std::invalid_argument("byte offset is not an element multiple");
  }
  geometry.offset = static_cast<int64_t>(descriptor.byte_offset) / width;
  return geometry;
}

std::vector<int64_t> base_shape_of(TensorDescriptor const &descriptor) {
  if (descriptor.base_rank > kMaxRank) {
    throw std::invalid_argument("base rank exceeds limit");
  }
  if (descriptor.base_rank == 0) {
    return {};
  }
  if (descriptor.base_shape == nullptr) {
    throw std::invalid_argument("base shape required");
  }
  return std::vector<int64_t>(descriptor.base_shape, descriptor.base_shape + descriptor.base_rank);
}

int64_t base_numel(std::vector<int64_t> const& shape) {
    bool empty = false;
    for (int64_t dim : shape) {
        if (dim < 0) {
            throw std::invalid_argument("negative base dimension");
        }
        empty |= dim == 0;
    }

    if (empty) {
        return 0;
    }

    int64_t numel = 1;
    for (int64_t dim : shape) {
        if (numel > std::numeric_limits<int64_t>::max() / dim) {
            throw std::invalid_argument("base shape element count overflow");
        }
        numel *= dim;
    }
    return numel;
}

/// Row-major storage leaf. Empty leaves keep their rank without constructing unused strides.
at::Tensor storage_leaf(TensorDescriptor const& descriptor, Geometry const& geometry,
                        at::Device device = at::Device(at::kCPU)) {
    auto shape = base_shape_of(descriptor);
    int64_t const numel = base_numel(shape);
    auto const width = static_cast<uint64_t>(geometry.width);
    if (descriptor.storage_bytes % width != 0 ||
        static_cast<uint64_t>(numel) != descriptor.storage_bytes / width) {
        throw std::invalid_argument("base shape does not match storage bytes");
    }
    if (numel == 0) {
        // The descriptor's actual view strides are applied after importing storage.
        return torch::empty_strided(shape, std::vector<int64_t>(shape.size(), 0),
                                    geometry.options.device(device));
    }
    if (descriptor.storage == nullptr) {
        throw std::invalid_argument("storage pointer required");
    }
    auto flat =
        torch::from_blob(const_cast<uint8_t*>(descriptor.storage), {numel}, geometry.options)
            .clone();
    return flat.to(device).reshape(shape);
}

at::Tensor expanded_view(at::Tensor const& root, Geometry const& geometry) {
    if (geometry.negative || geometry.offset != root.storage_offset()) {
        throw std::invalid_argument("expand recipe offset or stride mismatch");
    }
    auto expanded = root.expand(geometry.shape);
    for (size_t axis = 0; axis < geometry.shape.size(); ++axis) {
        if (geometry.shape[axis] > 1 &&
            expanded.stride(static_cast<int64_t>(axis)) != geometry.strides[axis]) {
            throw std::invalid_argument("expand recipe geometry mismatch");
        }
    }
    return expanded;
}

}  // namespace detail

at::Tensor tensor_from_descriptor(TensorDescriptor const &descriptor, at::Device device) {
  detail::Geometry const geometry = detail::geometry_of(descriptor);
  auto blob = detail::storage_leaf(descriptor, geometry);
  if (detail::view_kind(descriptor) == REFERENCE_VIEW_EXPAND) {
      return detail::expanded_view(blob.to(device), geometry);
  }
  if (!geometry.negative) {
      return blob.to(device).as_strided(geometry.shape, geometry.strides, geometry.offset);
  }
  int64_t const width = geometry.width;
  int64_t const numel = detail::base_numel(geometry.shape);
  if (numel == 0) {
      return torch::empty_strided(geometry.shape, std::vector<int64_t>(geometry.shape.size(), 0),
                                  geometry.options.device(device));
  }
  auto logical = torch::empty({numel}, geometry.options);
  uint8_t const *source_bytes = static_cast<uint8_t const *>(blob.data_ptr());
  uint8_t *destination_bytes = static_cast<uint8_t *>(logical.data_ptr());
  std::vector<int64_t> index(descriptor.rank, 0);
  for (int64_t element = 0; element < numel; ++element) {
    int64_t offset = geometry.offset;
    for (uint32_t axis = 0; axis < descriptor.rank; ++axis) {
      offset += index[axis] * geometry.strides[axis];
    }
    std::memcpy(destination_bytes + element * width, source_bytes + offset * width, static_cast<size_t>(width));
    for (int axis = static_cast<int>(descriptor.rank) - 1; axis >= 0; --axis) {
      index[static_cast<size_t>(axis)] += 1;
      if (index[static_cast<size_t>(axis)] < geometry.shape[static_cast<size_t>(axis)]) {
        break;
      }
      index[static_cast<size_t>(axis)] = 0;
    }
  }
  return logical.to(device).reshape(geometry.shape);
}

namespace {
NormalizedView normalized_geometry(detail::Geometry geometry) {
  NormalizedView view {std::move(geometry.shape),std::move(geometry.strides),{},geometry.offset};
  for (size_t axis=0;axis<view.strides.size();++axis) {
    if (view.strides[axis]>=0) continue;
    view.reversed.push_back(static_cast<int64_t>(axis));
    if (view.shape[axis]<=1) {view.strides[axis]=0;continue;}
    view.offset+=(view.shape[axis]-1)*view.strides[axis];
    view.strides[axis]=-view.strides[axis];
  }
  return view;
}
}  // namespace

TensorDescriptor const& tensor_descriptor_at(TensorDescriptor const* descriptors, size_t index) {
    auto const* cursor = reinterpret_cast<uint8_t const*>(descriptors);
    for (size_t ordinal = 0; ordinal < index; ++ordinal) {
        auto const& descriptor = *reinterpret_cast<TensorDescriptor const*>(cursor);
        check_header(descriptor.abi_version, descriptor.struct_size, detail::kTensorPrefix);
        if (descriptor.struct_size % alignof(TensorDescriptor) != 0) {
            throw std::invalid_argument("tensor descriptor array stride is misaligned");
        }
        cursor += descriptor.struct_size;
    }
    return *reinterpret_cast<TensorDescriptor const*>(cursor);
}

at::Tensor view_from_shared(TensorDescriptor const &descriptor,
                            std::unordered_map<uint32_t, at::Tensor> &storages,
                            at::Device device) {
  detail::Geometry const geometry = detail::geometry_of(descriptor);
  uint32_t const storage_key =
      descriptor.struct_size >= detail::kTensorPrefix ? descriptor.storage_key : 0;
  if (storage_key == 0) {
    return tensor_from_descriptor(descriptor, device);
  }
  auto found = storages.find(storage_key);
  if (found == storages.end()) {
    found = storages.emplace(storage_key, detail::storage_leaf(descriptor, geometry, device)).first;
  }
  if (detail::view_kind(descriptor) == REFERENCE_VIEW_EXPAND) {
      return detail::expanded_view(found->second, geometry);
  }
  if (geometry.negative) {
    auto view=normalized_geometry(geometry);
    return found->second.as_strided(view.shape,view.strides,view.offset).flip(view.reversed);
  }
  return found->second.as_strided(geometry.shape, geometry.strides, geometry.offset);
}

void remember_normalized_view(ReferenceCase &prepared,size_t index,TensorDescriptor const &descriptor) {
  auto geometry=detail::geometry_of(descriptor);
  if (detail::view_kind(descriptor) == REFERENCE_VIEW_EXPAND) {
      prepared.expanded_inputs.push_back(index);
  }
  if (geometry.negative) prepared.normalized_views.emplace(index,normalized_geometry(std::move(geometry)));
}
at::Tensor input_view(ReferenceCase const& prepared, size_t index, at::Tensor const& root) {
    if (std::find(prepared.expanded_inputs.begin(), prepared.expanded_inputs.end(), index) !=
        prepared.expanded_inputs.end()) {
        return root.expand(prepared.inputs[index].sizes());
    }
    if (!prepared.normalized_views.empty()) {
        auto found = prepared.normalized_views.find(index);
        if (found != prepared.normalized_views.end()) {
            auto const& view = found->second;
            return root.as_strided(view.shape, view.strides, view.offset).flip(view.reversed);
        }
    }
    auto const& source = prepared.inputs[index];
    if (root.numel() == 0 && root.sizes() == source.sizes() && root.strides() == source.strides() &&
        root.storage_offset() == source.storage_offset()) {
        return root;
    }
    return root.as_strided(source.sizes(), source.strides(), source.storage_offset());
}
