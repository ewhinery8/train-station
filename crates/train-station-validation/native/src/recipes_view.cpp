#include "recipe_ids.hpp"
#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace recipes {

namespace {

int64_t wrapped_dim(at::Tensor const &tensor, int64_t dim) {
  int64_t const rank = tensor.dim();
  if (rank == 0) {
    reject_kind(REFERENCE_KIND_INDEX, "view dim requires a positive rank");
  }
  int64_t const wrapped = dim < 0 ? dim + rank : dim;
  if (wrapped < 0 || wrapped >= rank) {
    reject_kind(REFERENCE_KIND_INDEX, "view dim is out of bounds");
  }
  return wrapped;
}

void require_expand(at::Tensor const &input, std::vector<int64_t> const &shape) {
  if (static_cast<int64_t>(shape.size()) < input.dim()) {
    reject_kind(REFERENCE_KIND_SHAPE, "expand rank is smaller than the parent");
  }
  int64_t const leading = static_cast<int64_t>(shape.size()) - input.dim();
  for (int64_t axis = 0; axis < static_cast<int64_t>(shape.size()); ++axis) {
    int64_t const size = axis < leading ? 1 : input.size(axis - leading);
    int64_t const wanted = shape[static_cast<size_t>(axis)];
    if (wanted != size && size != 1) {
      reject_kind(REFERENCE_KIND_SHAPE, "expand size must match or the parent dim must be 1");
    }
  }
}

void require_slice(at::Tensor const &input, int64_t dim, int64_t start, int64_t end) {
  int64_t const axis = wrapped_dim(input, dim);
  int64_t const size = input.size(axis);
  if (start > end || end > size || start < 0) {
    reject_kind(REFERENCE_KIND_INDEX, "slice range is out of bounds");
  }
}

}  // namespace

at::Tensor view_probe(at::Tensor input, std::vector<uint8_t> const &attributes) {
  if (attributes.size() < 4 || attributes.size() % 4 != 0) {
    throw std::invalid_argument("view probe attributes must be whole words");
  }
  auto const opcode = static_cast<ViewProbeOpcode>(read_u32(attributes, 0));
  if (opcode == ViewProbeOpcode::Narrow) {
    if (attributes.size() != 16) {
      throw std::invalid_argument("narrow probe requires dim, start and length");
    }
    // Signed words preserve negative dimensions and starts in the existing u32 wire format.
    int64_t const dim = std::bit_cast<int32_t>(read_u32(attributes, 1));
    int64_t const start = std::bit_cast<int32_t>(read_u32(attributes, 2));
    int64_t const length = read_u32(attributes, 3);
    int64_t const axis = wrapped_dim(input, dim);
    int64_t const size = input.size(axis);
    if (start < -size || start > size) {
      reject_kind(REFERENCE_KIND_INDEX, "narrow start is out of bounds");
    }
    int64_t const origin = start < 0 ? start + size : start;
    if (length > size - origin) {
      reject_kind(REFERENCE_KIND_INDEX, "narrow window is out of bounds");
    }
    return input.narrow(dim, start, length);
  }
  if (opcode == ViewProbeOpcode::Expand) {
    uint32_t rank = read_u32(attributes, 1);
    std::vector<int64_t> shape;
    shape.reserve(rank);
    for (uint32_t axis = 0; axis < rank; ++axis) {
      shape.push_back(static_cast<int64_t>(read_u32(attributes, 2 + axis)));
    }
    require_expand(input, shape);
    return input.expand(shape);
  }
  if (opcode == ViewProbeOpcode::Slice) {
    int64_t const dim = static_cast<int64_t>(read_u32(attributes, 1));
    int64_t const start = static_cast<int64_t>(read_u32(attributes, 2));
    int64_t const end = static_cast<int64_t>(read_u32(attributes, 3));
    require_slice(input, dim, start, end);
    return input.slice(dim, start, end, 1);
  }
  if (opcode == ViewProbeOpcode::SliceTranspose) {
    int64_t const dim = static_cast<int64_t>(read_u32(attributes, 1));
    int64_t const start = static_cast<int64_t>(read_u32(attributes, 2));
    int64_t const end = static_cast<int64_t>(read_u32(attributes, 3));
    require_slice(input, dim, start, end);
    auto sliced = input.slice(dim, start, end, 1);
    wrapped_dim(sliced, static_cast<int64_t>(read_u32(attributes, 4)));
    wrapped_dim(sliced, static_cast<int64_t>(read_u32(attributes, 5)));
    return sliced.transpose(static_cast<int64_t>(read_u32(attributes, 4)),
                            static_cast<int64_t>(read_u32(attributes, 5)));
  }
  throw std::invalid_argument("unknown view probe");
}

float fill_scalar(std::vector<uint8_t> const &attributes) {
  if (attributes.size() != 4) {
    throw std::invalid_argument("fill attributes must be 4 bytes");
  }
  float scalar = 0.0f;
  std::memcpy(&scalar, attributes.data(), 4);
  return scalar;
}

}  // namespace recipes
