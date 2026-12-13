#include "dtype_map.hpp"
#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace recipes {

namespace {

// Absent dtype keeps PyTorch's default. Half sum, prod and mean therefore publish half.

/// Decodes the optional dtype suffix: `255`, the registered dtype name, `0`, then its version.
/// 128-bit integers have no LibTorch scalar type.
std::optional<at::ScalarType> read_dtype_suffix(uint8_t const *bytes, size_t size) {
  if (size == 0) {
    return std::nullopt;
  }
  if (bytes[0] != 255 || size < 3) {
    throw std::invalid_argument("dtype attributes are malformed");
  }
  size_t end = 1;
  while (end < size && bytes[end] != 0) {
    ++end;
  }
  if (end == size) {
    throw std::invalid_argument("dtype attributes are malformed");
  }
  std::string const name(reinterpret_cast<char const *>(bytes + 1), end - 1);
  static std::pair<char const *, at::ScalarType> const kinds[] = {
      {"f32", at::kFloat},
      {"f64", at::kDouble},
      {"f16", at::kHalf},
      {"bf16", at::kBFloat16},
      {"c64", at::kComplexFloat},
      {"c128", at::kComplexDouble},
      {"bool", at::kBool},
      {"i8", at::kChar},
      {"u8", at::kByte},
      {"i16", at::kShort},
      {"u16", at::kUInt16},
      {"i32", at::kInt},
      {"u32", at::kUInt32},
      {"i64", at::kLong},
      {"u64", at::kUInt64},
  };
  for (auto const &kind : kinds) {
    if (name == kind.first) {
      return kind.second;
    }
  }
  if (name == "i128" || name == "u128") {
    throw ReferenceUnsupported("128-bit integers have no LibTorch scalar type");
  }
  throw std::invalid_argument("unknown reduction dtype");
}

/// The requested dtype. Absent dtype keeps PyTorch's default, so half publishes half.
std::optional<at::ScalarType> result_dtype(ReduceAttr const &attr) {
  return attr.dtype;
}

bool reduced_axis(std::vector<int64_t> const &dims, int64_t axis, int64_t rank) {
  if (dims.empty()) {
    return rank > 0;
  }
  for (int64_t dim : dims) {
    int64_t const wrapped = dim < 0 ? dim + rank : dim;
    if (wrapped == axis) {
      return true;
    }
  }
  return false;
}

float read_f32(std::vector<uint8_t> const &attributes) {
  float value = 0.0f;
  if (attributes.size() < 4) {
    throw std::invalid_argument("norm attributes are truncated");
  }
  std::memcpy(&value, attributes.data(), 4);
  return value;
}

uint64_t read_u64(std::vector<uint8_t> const &attributes) {
  uint64_t value = 0;
  if (attributes.size() < 8) {
    throw std::invalid_argument("variance attributes are truncated");
  }
  std::memcpy(&value, attributes.data(), 8);
  return value;
}

}  // namespace

ReduceAttr read_reduce(std::vector<uint8_t> const &attributes) {
  if (attributes.size() < 5) {
    throw std::invalid_argument("reduction attributes are truncated");
  }
  uint32_t count = 0;
  std::memcpy(&count, attributes.data() + 1, 4);
  size_t const axes_end = 5u + static_cast<size_t>(count) * 8u;
  if (attributes.size() < axes_end) {
    throw std::invalid_argument("reduction attributes are truncated");
  }
  ReduceAttr attr;
  attr.dtype = read_dtype_suffix(attributes.data() + axes_end, attributes.size() - axes_end);
  attr.keepdim = attributes[0] != 0;
  attr.dims.reserve(count);
  for (uint32_t index = 0; index < count; ++index) {
    int64_t dim = 0;
    std::memcpy(&dim, attributes.data() + 5 + static_cast<size_t>(index) * 8u, 8);
    attr.dims.push_back(dim);
  }
  return attr;
}

void check_axes(at::Tensor const &input, std::vector<int64_t> const &dims) {
  int64_t const rank = input.dim();
  int64_t const extent = std::max<int64_t>(rank, 1);
  std::vector<char> seen(static_cast<size_t>(extent), 0);
  for (int64_t dim : dims) {
    int64_t const axis = dim < 0 ? dim + extent : dim;
    if (axis < 0 || axis >= extent) {
      reject_kind(REFERENCE_KIND_INDEX, "dimension is out of range");
    }
    if (seen[static_cast<size_t>(axis)]) {
      reject_kind(REFERENCE_KIND_SHAPE, "duplicate reduction dimension");
    }
    seen[static_cast<size_t>(axis)] = 1;
  }
}

void reject_empty_extreme(at::Tensor const &input, ReduceAttr const &attr, char const *name) {
  int64_t const rank = input.dim();
  if (rank == 0) {
    return;
  }
  int64_t reduced = 1;
  int64_t outputs = 1;
  bool any_reduced = false;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (reduced_axis(attr.dims, axis, rank)) {
      reduced *= input.size(axis);
      any_reduced = true;
    } else {
      outputs *= input.size(axis);
    }
  }
  if (!any_reduced) {
    reduced = input.numel();
    outputs = 1;
  }
  if (reduced == 0 && outputs > 0) {
    reject_kind(REFERENCE_KIND_EXECUTION, name);
  }
}

at::Tensor arg_reduce(at::Tensor const &input, ReduceAttr const &attr, bool minimum) {
  if (attr.dims.size() > 1) {
    reject_kind(REFERENCE_KIND_SHAPE, "arg reduction requires at most one dimension");
  }
  reject_empty_extreme(
      input, attr,
      minimum ? "argmin of an empty reduction has no identity"
              : "argmax of an empty reduction has no identity");

  // No axis is the flattened overload: ATen reduces every axis and, with keepdim, keeps each
  // reduced axis at size one.
  std::optional<int64_t> const dim =
      attr.dims.empty() ? std::nullopt : std::optional<int64_t>(attr.dims[0]);
  if (minimum) {
    return at::argmin(input, dim, attr.keepdim);
  }
  return at::argmax(input, dim, attr.keepdim);
}

std::vector<at::Tensor> extreme_pair(at::Tensor const &input, ReduceAttr const &attr,
                                     bool minimum) {
  if (attr.dims.size() != 1) {
    reject_kind(REFERENCE_KIND_SHAPE, "min/max with a dimension requires one dimension");
  }
  reject_empty_extreme(
      input, attr,
      minimum ? "min of an empty reduction has no identity"
              : "max of an empty reduction has no identity");

  auto const winners = minimum ? at::min(input, attr.dims[0], attr.keepdim)
                               : at::max(input, attr.dims[0], attr.keepdim);

  return {std::get<0>(winners), std::get<1>(winners)};
}

at::Tensor extreme_all(at::Tensor const &input, bool minimum) {
  reject_empty_extreme(
      input, ReduceAttr{false, {}, std::nullopt},
      minimum ? "min of an empty reduction has no identity"
              : "max of an empty reduction has no identity");

  return minimum ? at::min(input) : at::max(input);
}

at::Tensor mask_reduce(at::Tensor const &input, ReduceAttr const &attr, bool every) {
  if (!attr.dims.empty()) {
    auto const dims = at::IntArrayRef(attr.dims);
    return every ? at::all(input, dims, attr.keepdim) : at::any(input, dims, attr.keepdim);
  }
  at::Tensor result = every ? at::all(input) : at::any(input);
  if (attr.keepdim && input.dim() > 0) {
    result = result.reshape(std::vector<int64_t>(static_cast<size_t>(input.dim()), 1));
  }
  return result;
}

at::Tensor prod_reduce(at::Tensor const &input, ReduceAttr const &attr) {
  if (attr.dims.empty() || attr.dims.size() != 1) {
    if (attr.dims.size() <= 1) {
      auto result = at::prod(input, result_dtype(attr));
      if (!attr.keepdim || input.dim() == 0) {
        return result;
      }
      return result.reshape(std::vector<int64_t>(static_cast<size_t>(input.dim()), 1));
    }
  } else {
    return at::prod(input, attr.dims[0], attr.keepdim, result_dtype(attr));
  }
  // Empty inputs need no flattened contraction extent, which can overflow even
  // when every published tensor is empty. Descending axes keep original indices.
  if (input.numel() == 0) {
      auto result = input;
      for (int64_t axis = input.dim(); axis-- > 0;) {
          if (reduced_axis(attr.dims, axis, input.dim())) {
              result = at::prod(result, axis, attr.keepdim, result_dtype(attr));
          }
      }
      return result;
  }
  int64_t const rank = input.dim();
  std::vector<int64_t> perm;
  std::vector<int64_t> kept;
  int64_t reduced_extent = 1;
  std::vector<char> reduced(static_cast<size_t>(rank), 0);
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (reduced_axis(attr.dims, axis, rank)) {
      reduced[static_cast<size_t>(axis)] = 1;
      reduced_extent *= input.size(axis);
    } else {
      perm.push_back(axis);
      kept.push_back(input.size(axis));
    }
  }
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (reduced[static_cast<size_t>(axis)]) {
      perm.push_back(axis);
    }
  }
  kept.push_back(reduced_extent);
  auto flat = input.permute(perm).contiguous().reshape(kept);
  auto result = at::prod(flat, flat.dim() - 1, false, result_dtype(attr));
  if (!attr.keepdim) {
    return result;
  }
  std::vector<int64_t> shape(static_cast<size_t>(rank), 1);
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (!reduced[static_cast<size_t>(axis)]) {
      shape[static_cast<size_t>(axis)] = input.size(axis);
    }
  }
  return result.reshape(shape);
}

at::Tensor sum_reduce(at::Tensor const &input, ReduceAttr const &attr) {
  if (attr.dims.empty()) {
    auto result = at::sum(input, result_dtype(attr));
    if (!attr.keepdim || input.dim() == 0) {
      return result;
    }
    return result.reshape(std::vector<int64_t>(static_cast<size_t>(input.dim()), 1));
  }
  return at::sum(input, attr.dims, attr.keepdim, result_dtype(attr));
}

AxisAttr read_axis(std::vector<uint8_t> const &attributes) {
  AxisAttr attr;
  attr.dim = read_dim(attributes);
  attr.dtype = read_dtype_suffix(attributes.data() + 8, attributes.size() - 8);
  return attr;
}

int64_t read_dim(std::vector<uint8_t> const &attributes) {
  int64_t dim = 0;
  if (attributes.size() < 8) {
    throw std::invalid_argument("axis attributes are truncated");
  }
  std::memcpy(&dim, attributes.data(), 8);
  return dim;
}

at::Tensor vector_norm(at::Tensor const& input, std::vector<uint8_t> const& attributes) {
    if (attributes.size() < 9) {
        reject_kind(REFERENCE_KIND_SHAPE, "norm attributes are truncated");
    }
    float const order = read_f32(attributes);
    if (order != order) {
        reject_kind(REFERENCE_KIND_EXECUTION, "norm order is not a real number");
    }
    std::vector<uint8_t> rest(attributes.begin() + 4, attributes.end());
    auto attr = read_reduce(rest);
    check_axes(input, attr.dims);
    at::Scalar ord(order);
    try {
        if (attr.dims.empty()) {
            return at::linalg_vector_norm(input, ord, std::nullopt, attr.keepdim, attr.dtype);
        }
        return at::linalg_vector_norm(input, ord, attr.dims, attr.keepdim, attr.dtype);
    } catch (c10::Error const& error) {
        std::string const message = error.what_without_backtrace();
        if (message.find("linalg.vector_norm: dtype should be") != std::string::npos ||
            message.find("linalg.vector_norm: the dtype of the input") != std::string::npos) {
            note_kind(REFERENCE_KIND_DTYPE);
        } else if (message.find("does not have an identity") != std::string::npos) {
            note_kind(REFERENCE_KIND_EXECUTION);
        }
        throw;
    }
}

at::Tensor moment_reduce(at::Tensor const &input, std::vector<uint8_t> const &attributes, bool deviation) {
  if (attributes.size() < 13) {
    reject_kind(REFERENCE_KIND_SHAPE, "variance attributes are truncated");
  }
  auto correction = static_cast<int64_t>(read_u64(attributes));
  std::vector<uint8_t> rest(attributes.begin() + 8, attributes.end());
  auto attr = read_reduce(rest);
  check_axes(input, attr.dims);
  at::Scalar bessel(correction);
  if (deviation) {
    if (attr.dims.empty()) {
      return at::std(input, std::nullopt, bessel, attr.keepdim);
    }
    return at::std(input, attr.dims, bessel, attr.keepdim);
  }
  if (attr.dims.empty()) {
    return at::var(input, std::nullopt, bessel, attr.keepdim);
  }
  return at::var(input, attr.dims, bessel, attr.keepdim);
}

at::Tensor mean_reduce(at::Tensor const &input, ReduceAttr const &attr) {
  if (attr.dims.empty()) {
    auto result = at::mean(input, result_dtype(attr));
    if (!attr.keepdim || input.dim() == 0) {
      return result;
    }
    return result.reshape(std::vector<int64_t>(static_cast<size_t>(input.dim()), 1));
  }
  return at::mean(input, attr.dims, attr.keepdim, result_dtype(attr));
}

}  // namespace recipes
