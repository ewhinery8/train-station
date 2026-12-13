// Integer quotient, bitwise, shift and cast recipes against ATen.
//
// ATen has no typed kind for most failures here and, for several domains, no failure at all
// (signed MIN / -1 is undefined behavior). Each recipe therefore states the kind of the workspace
// contract it checks before ATen runs, and a case the contract rejects never reaches an ATen path
// that would crash or return a value the workspace refuses to produce. The shifts are the
// exception: ATen defines every count, so their operands go to ATen unchanged.
#include "dtype_map.hpp"
#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// Floats are the workspace's Dtype error. Bool is left to ATen, which refuses it where the
// workspace has no rule either (div_trunc, shifts), so the probe table records ATen's own failure.
void require_not_float(at::Tensor const &tensor, char const *message) {
  if (at::isFloatingType(tensor.scalar_type())) {
    reject_kind(REFERENCE_KIND_DTYPE, message);
  }
}

/// Lowest logical index of `invalid` (a Bool tensor over the broadcast shape), or -1.
int64_t first_true(at::Tensor const &invalid) {
  auto flat = invalid.contiguous().flatten();
  if (flat.numel() == 0 || !flat.any().item<bool>()) {
    return -1;
  }
  return flat.nonzero()[0][0].item<int64_t>();
}

void reject_at(uint32_t kind, char const *message, int64_t index) {
  note_kind(kind);
  TORCH_CHECK(false, message, " at index ", index);
}

// `torch.div(left, right, rounding_mode="trunc")`. A pair whose ATen `result_type` is floating
// (an integer with a float, F32 with F64, a rank-zero scalar of another float dtype) is handed to
// ATen unchanged: both operands convert to the common float and the quotient is truncated there,
// with IEEE results for NaN and infinities and for a zero divisor (`+-inf`, NaN for 0 / 0). An
// integer pair keeps the workspace's boundary failures (Execution) at the lowest logical index:
// zero divisor and signed MIN / -1; ATen's own zero-divisor error is untyped and its MIN / -1
// traps.
at::Tensor div_trunc(std::vector<at::Tensor> const &inputs) {
  require_inputs(inputs, 2, "div_trunc");
  auto const &left = inputs[0];
  auto const &right = inputs[1];
  require_broadcast(left, right);
  if (at::isFloatingType(at::result_type(left, right))) {
    return at::div(left, right, "trunc");
  }
  if (!domain_skipped()) {
    auto const wide = at::broadcast_tensors({left, right});
    int64_t const zero = first_true(at::eq(wide[1], 0));
    int64_t overflow = -1;
    auto const type = at::promote_types(left.scalar_type(), right.scalar_type());
    if (at::isSignedType(type)) {
      int64_t const bits = static_cast<int64_t>(c10::elementSize(type)) * 8;
      int64_t const minimum = bits == 64 ? std::numeric_limits<int64_t>::min()
                                         : -(static_cast<int64_t>(1) << (bits - 1));
      overflow = first_true(
          at::logical_and(at::eq(wide[0].to(at::kLong), minimum), at::eq(wide[1].to(at::kLong), -1)));
    }
    int64_t const first = zero < 0 ? overflow : overflow < 0 ? zero : std::min(zero, overflow);
    if (first >= 0) {
      reject_at(REFERENCE_KIND_EXECUTION,
                first == zero ? "integer division by zero" : "signed integer quotient overflow",
                first);
    }
  }
  return at::div(left, right, "trunc");
}

template <typename Op>
at::Tensor bitwise(std::vector<at::Tensor> const &inputs, char const *name, Op op) {
  require_inputs(inputs, 2, name);
  require_broadcast(inputs[0], inputs[1]);
  // A floating operand is ATen's own refusal ("not implemented for 'Float'"), classified as the
  // workspace's Dtype error after ATen raised it: the reference row is LibTorch's behavior, not
  // a precheck of the workspace rule.
  bool const floating = at::isFloatingType(inputs[0].scalar_type()) ||
                        at::isFloatingType(inputs[1].scalar_type());
  try {
    return op(inputs[0], inputs[1]);
  } catch (c10::Error const &) {
    if (floating) {
      reject_kind(REFERENCE_KIND_DTYPE, "bitwise operations require integer or Bool operands");
    }
    throw;
  }
}

// ATen defines every shift count (`lshift_kernel`, `rshift_kernel`: a count below zero or at
// least the bit width gives 0 for a left shift and the sign fill for a right shift), so nothing is
// checked here and the shift itself is ATen's. ATen promotes a pair of different
// dtypes (`i8 << i32` is `i32`, and a rank-zero operand does not outrank a dimensioned one inside
// its category). Both shifts hand their operands over unchanged and return ATen's promoted result
// as the reference; a floating operand and a pair ATen cannot promote are refused here, as the
// workspace's Dtype error.
template <typename Op>
at::Tensor shift(std::vector<at::Tensor> const &inputs, char const *name, Op op) {
  require_inputs(inputs, 2, name);
  auto const &value = inputs[0];
  auto const &count = inputs[1];
  require_not_float(value, "shifts require an integer left operand");
  require_not_float(count, "shift counts must be integers or Bool");
  require_broadcast(value, count);
  // ATen's `promoteTypes` has no rule for `u16`, `u32` and `u64` beside another dtype and raises
  // while the result type is computed; that refusal is the workspace's Dtype error.
  try {
    static_cast<void>(at::result_type(value, count));
  } catch (c10::Error const &) {
    reject_kind(REFERENCE_KIND_DTYPE, "no promotion exists for these shift operand dtypes");
  }
  return op(value, count);
}

// Conversions that are defined for every value and every mode: to a float, from Bool, or an
// integer widening that keeps the whole range. The rest are mode dependent.
bool always_defined(at::ScalarType source, at::ScalarType target) {
  if (at::isFloatingType(target) || at::isComplexType(target) || source == at::kBool) {
    return true;
  }
  if (!at::isIntegralType(source, false) || !at::isIntegralType(target, false)) {
    return false;
  }
  int64_t const source_bits = static_cast<int64_t>(c10::elementSize(source)) * 8;
  int64_t const target_bits = static_cast<int64_t>(c10::elementSize(target)) * 8;
  bool const source_signed = at::isSignedType(source);
  bool const target_signed = at::isSignedType(target);
  if (source_signed == target_signed) {
    return target_bits >= source_bits;
  }
  return !source_signed && target_signed && target_bits > source_bits;
}

// Attributes: u32 target dtype code, u32 mode (0 Exact, 1 Truncate, 2 Saturate). Truncate is
// `Tensor::to`, which agrees with the workspace for in-range values; Exact and Saturate have no
// ATen counterpart and are answered only where the conversion cannot depend on the mode.
at::Tensor cast(std::vector<at::Tensor> const &inputs, std::vector<uint8_t> const &attributes) {
  require_inputs(inputs, 1, "cast");
  if (attributes.size() != 8) {
    throw std::invalid_argument("cast attributes must be 8 bytes");
  }
  uint32_t target_code = 0;
  uint32_t mode = 0;
  std::memcpy(&target_code, attributes.data(), 4);
  std::memcpy(&mode, attributes.data() + 4, 4);
  if (mode > 2) {
    throw std::invalid_argument("cast mode");
  }
  auto const target = dtype_info(target_code).type;
  if (mode != 1 && !always_defined(inputs[0].scalar_type(), target)) {
    throw ReferenceUnsupported("cast mode has no LibTorch equivalent for this dtype pair");
  }
  return inputs[0].to(target);
}

}  // namespace

at::Tensor run_int_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                          std::vector<uint8_t> const &attributes) {
  switch (recipe_id) {
    case RecipeId::DivTrunc:
      return div_trunc(inputs);
    case RecipeId::BitwiseAnd:
      return bitwise(inputs, "bitwise_and", [](at::Tensor const &a, at::Tensor const &b) {
        return at::bitwise_and(a, b);
      });
    case RecipeId::BitwiseOr:
      return bitwise(inputs, "bitwise_or", [](at::Tensor const &a, at::Tensor const &b) {
        return at::bitwise_or(a, b);
      });
    case RecipeId::BitwiseXor:
      return bitwise(inputs, "bitwise_xor", [](at::Tensor const &a, at::Tensor const &b) {
        return at::bitwise_xor(a, b);
      });
    case RecipeId::BitwiseNot:
      require_inputs(inputs, 1, "bitwise_not");
      require_not_float(inputs[0], "bitwise_not requires an integer or Bool operand");
      return at::bitwise_not(inputs[0]);
    case RecipeId::ShiftLeft:
      return shift(inputs, "shift_left", [](at::Tensor const &a, at::Tensor const &b) {
        return at::bitwise_left_shift(a, b);
      });
    case RecipeId::ShiftRight:
      return shift(inputs, "shift_right", [](at::Tensor const &a, at::Tensor const &b) {
        return at::bitwise_right_shift(a, b);
      });
    case RecipeId::Cast:
      return cast(inputs, attributes);
    default:
      throw std::invalid_argument("unknown recipe");
  }
}
