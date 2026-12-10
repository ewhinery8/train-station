#pragma once

#include "train_station_reference.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

/// A request the reference cannot answer by construction (for example I128/U128, which LibTorch
/// has no scalar type for). Surfaces as REFERENCE_UNSUPPORTED, never as a value divergence.
class ReferenceUnsupported : public std::exception {
 public:
  explicit ReferenceUnsupported(std::string message) : message_(std::move(message)) {}
  char const *what() const noexcept override { return message_.c_str(); }

 private:
  std::string message_;
};

struct DtypeInfo {
  at::ScalarType type;
  int64_t width;
};

/// ABI dtype code to the LibTorch scalar type and element width in bytes.
inline DtypeInfo dtype_info(uint32_t code) {
  switch (code) {
    case REFERENCE_DTYPE_C64:
      return {at::kComplexFloat, 8};
    case REFERENCE_DTYPE_C128:
      return {at::kComplexDouble, 16};
    case REFERENCE_DTYPE_F16:
      return {at::kHalf, 2};
    case REFERENCE_DTYPE_BF16:
      return {at::kBFloat16, 2};
    case REFERENCE_DTYPE_F32:
      return {at::kFloat, 4};
    case REFERENCE_DTYPE_BOOL:
      return {at::kBool, 1};
    case REFERENCE_DTYPE_I64:
      return {at::kLong, 8};
    case REFERENCE_DTYPE_F64:
      return {at::kDouble, 8};
    case REFERENCE_DTYPE_I8:
      return {at::kChar, 1};
    case REFERENCE_DTYPE_U8:
      return {at::kByte, 1};
    case REFERENCE_DTYPE_I16:
      return {at::kShort, 2};
    case REFERENCE_DTYPE_U16:
      return {at::kUInt16, 2};
    case REFERENCE_DTYPE_I32:
      return {at::kInt, 4};
    case REFERENCE_DTYPE_U32:
      return {at::kUInt32, 4};
    case REFERENCE_DTYPE_U64:
      return {at::kUInt64, 8};
    case REFERENCE_DTYPE_I128:
    case REFERENCE_DTYPE_U128:
      throw ReferenceUnsupported("128-bit integers have no LibTorch scalar type");
    default:
      throw std::invalid_argument("unsupported dtype");
  }
}

/// LibTorch scalar type to its ABI dtype code.
inline uint32_t dtype_code(at::ScalarType type) {
  switch (type) {
    case at::kComplexFloat:
      return REFERENCE_DTYPE_C64;
    case at::kComplexDouble:
      return REFERENCE_DTYPE_C128;
    case at::kHalf:
      return REFERENCE_DTYPE_F16;
    case at::kBFloat16:
      return REFERENCE_DTYPE_BF16;
    case at::kFloat:
      return REFERENCE_DTYPE_F32;
    case at::kBool:
      return REFERENCE_DTYPE_BOOL;
    case at::kLong:
      return REFERENCE_DTYPE_I64;
    case at::kDouble:
      return REFERENCE_DTYPE_F64;
    case at::kChar:
      return REFERENCE_DTYPE_I8;
    case at::kByte:
      return REFERENCE_DTYPE_U8;
    case at::kShort:
      return REFERENCE_DTYPE_I16;
    case at::kUInt16:
      return REFERENCE_DTYPE_U16;
    case at::kInt:
      return REFERENCE_DTYPE_I32;
    case at::kUInt32:
      return REFERENCE_DTYPE_U32;
    case at::kUInt64:
      return REFERENCE_DTYPE_U64;
    default:
      throw std::invalid_argument("unsupported output dtype");
  }
}
