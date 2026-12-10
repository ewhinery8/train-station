#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <c10/util/complex.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using recipes::binary;
using recipes::fill_scalar;
using recipes::unary;

namespace {

// The integer quotient and fmod reject a zero divisor at its lowest logical position
// (`ZeroDivisionError` in PyTorch, and the workspace's Execution error). A floating result never
// gets here: `x / 0` is +-inf and `fmod(x, 0)` is NaN, and ATen computes them.
void check_divisor(at::Tensor const& dividend, at::Tensor const& divisor, char const* message) {
    if (domain_skipped()) {
        return;
    }
    if (at::broadcast_tensors({dividend, divisor})[0].numel() != 0) {
        auto zero = at::eq(divisor.contiguous(), 0).flatten();
        if (zero.any().item<bool>()) {
            note_kind(REFERENCE_KIND_EXECUTION);
            TORCH_CHECK(false, message, " at index ", zero.nonzero()[0][0].item<int64_t>());
        }
    }
}

at::Scalar wrapped_scalar(std::vector<uint8_t> const& attributes) {
    if (attributes.size() == sizeof(double)) {
        double value;
        std::memcpy(&value, attributes.data(), sizeof(value));
        return at::Scalar(value);
    }
    if (attributes.size() == 9 && attributes[8] == 1) {
        uint64_t word = 0;
        for (size_t index = 0; index < 8; ++index) {
            word |= static_cast<uint64_t>(attributes[index]) << (index * 8);
        }
        return at::Scalar(std::bit_cast<int64_t>(word));
    }
    if (attributes.size() == 2 && attributes[0] <= 1 && attributes[1] == 2) {
        return at::Scalar(attributes[0] != 0);
    }
    if (attributes.size() == 17 && attributes[16] == 3) {
        double real;
        double imaginary;
        std::memcpy(&real, attributes.data(), sizeof(real));
        std::memcpy(&imaginary, attributes.data() + sizeof(real), sizeof(imaginary));
        return at::Scalar(c10::complex<double>(real, imaginary));
    }
    throw std::invalid_argument("invalid wrapped-number scalar attributes");
}

} // namespace

at::Tensor run_elementwise_recipe(RecipeId recipe_id, std::vector<at::Tensor> const& inputs,
                                  std::vector<uint8_t> const& attributes) {
    const bool scalar_recipe = recipe_id == RecipeId::Add || recipe_id == RecipeId::Sub ||
                               recipe_id == RecipeId::Mul || recipe_id == RecipeId::Div ||
                               recipe_id == RecipeId::Remainder || recipe_id == RecipeId::Fmod;
    if (inputs.size() == 1 && scalar_recipe) {
        const at::Scalar scalar = wrapped_scalar(attributes);
        const auto& input = inputs[0];
        try {
            switch (recipe_id) {
            case RecipeId::Add:
                return at::add(input, scalar);
            case RecipeId::Sub:
                return at::sub(input, scalar);
            case RecipeId::Mul:
                return at::mul(input, scalar);
            case RecipeId::Div:
                return at::div(input, scalar);
            case RecipeId::Remainder:
                return at::remainder(input, scalar);
            case RecipeId::Fmod:
                return at::fmod(input, scalar);
            default:
                break;
            }
        } catch (c10::Error const&) {
            if ((recipe_id == RecipeId::Sub &&
                 (input.scalar_type() == at::kBool || scalar.isBoolean())) ||
                ((recipe_id == RecipeId::Remainder || recipe_id == RecipeId::Fmod) &&
                 input.is_complex())) {
                note_kind(REFERENCE_KIND_DTYPE);
            }
            throw;
        }
    }
    switch (recipe_id) {
    case RecipeId::Add:
        return binary(inputs, "add", [](at::Tensor const& left, at::Tensor const& right) {
            return at::add(left, right);
        });
    case RecipeId::Mul:
        return binary(inputs, "mul", [](at::Tensor const& left, at::Tensor const& right) {
            return at::mul(left, right);
        });
    case RecipeId::Sub:
        return binary(inputs, "sub", [](at::Tensor const& left, at::Tensor const& right) {
            // ATen refuses a subtraction with a Bool operand (`sub_check`); the refusal is
            // classified as the workspace's Dtype error after ATen raised it.
            try {
                return at::sub(left, right);
            } catch (c10::Error const&) {
                if (left.scalar_type() == at::kBool || right.scalar_type() == at::kBool) {
                    reject_kind(REFERENCE_KIND_DTYPE, "sub does not support bool operands");
                }
                throw;
            }
        });
    case RecipeId::Square:
        return unary(inputs, "square", at::square);
    case RecipeId::Fill:
        if (attributes.size() == 48) {
            return run_constant_recipe(recipe_id, inputs, attributes);
        }
        require_n(inputs, 1, "fill");
        // fill_.Scalar retains a defined zero destination VJP; full_like detaches it.
        return inputs[0].clone().fill_(fill_scalar(attributes));
    case RecipeId::Div:
        return binary(inputs, "div", [](at::Tensor const& left, at::Tensor const& right) {
            // Integers convert to float first: x / 0 is +-inf and 0 / 0 is NaN, ATen's own result.
            return at::div(left, right);
        });
    case RecipeId::Eq:
        return binary(inputs, "eq", [](at::Tensor const& left, at::Tensor const& right) {
            return at::eq(left, right);
        });
    case RecipeId::Ne:
        return binary(inputs, "ne", [](at::Tensor const& left, at::Tensor const& right) {
            return at::ne(left, right);
        });
    case RecipeId::Lt:
        return binary(inputs, "lt", [](at::Tensor const& left, at::Tensor const& right) {
            return at::lt(left, right);
        });
    case RecipeId::Le:
        return binary(inputs, "le", [](at::Tensor const& left, at::Tensor const& right) {
            return at::le(left, right);
        });
    case RecipeId::Gt:
        return binary(inputs, "gt", [](at::Tensor const& left, at::Tensor const& right) {
            return at::gt(left, right);
        });
    case RecipeId::Ge:
        return binary(inputs, "ge", [](at::Tensor const& left, at::Tensor const& right) {
            return at::ge(left, right);
        });
    case RecipeId::LogicalAnd:
        return binary(inputs, "logical_and", [](at::Tensor const& left, at::Tensor const& right) {
            return at::logical_and(left, right);
        });
    case RecipeId::LogicalOr:
        return binary(inputs, "logical_or", [](at::Tensor const& left, at::Tensor const& right) {
            return at::logical_or(left, right);
        });
    case RecipeId::LogicalNot:
        return unary(inputs, "logical_not", at::logical_not);
    case RecipeId::Pow:
        return binary(inputs, "pow", [](at::Tensor const& left, at::Tensor const& right) {
            return at::pow(left, right);
        });
    case RecipeId::PowScalar: {
        require_n(inputs, 1, "pow_scalar");
        const at::Scalar exponent = attributes.size() == sizeof(float)
                                        ? at::Scalar(fill_scalar(attributes))
                                        : wrapped_scalar(attributes);
        try {
            return at::pow(inputs[0], exponent);
        } catch (std::exception const& error) {
            if (std::string(error.what()).find("without overflow") != std::string::npos ||
                (at::isIntegralType(inputs[0].scalar_type(), true) && exponent.isIntegral(true))) {
                note_kind(REFERENCE_KIND_DTYPE);
                TORCH_CHECK(false, error.what());
            }
            throw;
        }
    }
    case RecipeId::Fmod: {
        // Truncating-quotient fmod (sign of dividend): `std::fmod` /
        // `at::fmod`. Not `at::remainder` (floor quotient, sign of divisor /
        // Python modulo / torch.remainder).
        // An integer divisor of zero is an error (ZeroDivisionError); a floating result is ATen's
        // own: fmod(x, 0) is NaN.
        return binary(inputs, "fmod", [](at::Tensor const& left, at::Tensor const& right) {
            if (!at::isFloatingType(at::result_type(left, right))) {
                check_divisor(left, right, "fmod division by zero");
            }
            if (at::isIntegralType(right.scalar_type(), /*includeBool=*/false) &&
                at::isSignedType(right.scalar_type())) {
                // x % -1 is 0 for every x, but a signed MIN % -1 traps in the machine divide; x % 1
                // is the same 0 without the trap.
                return at::fmod(left, at::where(at::eq(right, -1), at::ones_like(right), right));
            }
            return at::fmod(left, right);
        });
    }
    case RecipeId::Exp:
        return unary(inputs, "exp", at::exp);
    case RecipeId::Exp2:
        return unary(inputs, "exp2", at::exp2);
    case RecipeId::Expm1:
        return unary(inputs, "expm1", at::expm1);
    case RecipeId::Log:
        return unary(inputs, "log", at::log);
    case RecipeId::Log2:
        return unary(inputs, "log2", at::log2);
    case RecipeId::Log10:
        return unary(inputs, "log10", at::log10);
    case RecipeId::Log1p:
        return unary(inputs, "log1p", at::log1p);
    case RecipeId::Sqrt:
        return unary(inputs, "sqrt", at::sqrt);
    case RecipeId::Rsqrt:
        return unary(inputs, "rsqrt", at::rsqrt);
    case RecipeId::Reciprocal:
        return unary(inputs, "reciprocal", at::reciprocal);
    case RecipeId::Abs:
        return unary(inputs, "abs", at::abs);
    case RecipeId::Neg:
        return unary(inputs, "neg", at::neg);
    case RecipeId::Sign:
        return unary(inputs, "sign", at::sign);
    case RecipeId::Sin:
        return unary(inputs, "sin", at::sin);
    case RecipeId::Cos:
        return unary(inputs, "cos", at::cos);
    case RecipeId::Tan:
        return unary(inputs, "tan", at::tan);
    case RecipeId::Asin:
        return unary(inputs, "asin", at::asin);
    case RecipeId::Acos:
        return unary(inputs, "acos", at::acos);
    case RecipeId::Atan:
        return unary(inputs, "atan", at::atan);
    case RecipeId::Sinh:
        return unary(inputs, "sinh", at::sinh);
    case RecipeId::Cosh:
        return unary(inputs, "cosh", at::cosh);
    case RecipeId::Tanh:
        return unary(inputs, "tanh", at::tanh);
    case RecipeId::Asinh:
        return unary(inputs, "asinh", at::asinh);
    case RecipeId::Acosh:
        return unary(inputs, "acosh", at::acosh);
    case RecipeId::Atanh:
        return unary(inputs, "atanh", at::atanh);
    case RecipeId::Erf:
        return unary(inputs, "erf", at::erf);
    case RecipeId::Erfc:
        return unary(inputs, "erfc", at::erfc);
    case RecipeId::Atan2:
        return binary(inputs, "atan2", [](at::Tensor const& left, at::Tensor const& right) {
            return at::atan2(left, right);
        });
    case RecipeId::Relu:
        return unary(inputs, "relu", at::relu);
    case RecipeId::LeakyRelu: {
        require_n(inputs, 1, "leaky_relu");
        double slope = 0.0;

        if (attributes.size() == sizeof(double)) {
            std::memcpy(&slope, attributes.data(), sizeof(double));
        } else {
            slope = fill_scalar(attributes);
        }

        return at::leaky_relu(inputs[0], c10::Scalar(slope));
    }
    case RecipeId::Sigmoid:
        return unary(inputs, "sigmoid", at::sigmoid);
    case RecipeId::Silu:
        return unary(inputs, "silu", at::silu);
    case RecipeId::Gelu: {
        require_n(inputs, 1, "gelu");
        char const* approximate = (!attributes.empty() && attributes[0] == 1) ? "tanh" : "none";
        return at::gelu(inputs[0], approximate);
    }
    case RecipeId::Clamp: {
        require_n(inputs, 1, "clamp");
        // Two bounds then an optional side byte: 1 is clamp_min (the minimum alone), 2 is
        // clamp_max (the maximum alone); the other bound is then ignored. The bounds are two f32
        // (8 or 9 bytes) or two f64 (16 or 17 bytes), the double Scalar ATen takes.
        size_t const size = attributes.size();
        bool const wide = size == 16 || size == 17;
        if (size != 8 && size != 9 && !wide) {
            throw std::invalid_argument(
                "clamp attributes must be 8 or 16 bytes and an optional side byte");
        }
        double min_value = 0.0;
        double max_value = 0.0;
        if (wide) {
            std::memcpy(&min_value, attributes.data(), 8);
            std::memcpy(&max_value, attributes.data() + 8, 8);
        } else {
            float min_narrow = 0.0f;
            float max_narrow = 0.0f;
            std::memcpy(&min_narrow, attributes.data(), 4);
            std::memcpy(&max_narrow, attributes.data() + 4, 4);
            min_value = min_narrow;
            max_value = max_narrow;
        }
        bool const has_side = size == 9 || size == 17;
        uint8_t const side = has_side ? static_cast<uint8_t>(attributes[size - 1]) : 0;
        if (side > 2) {
            throw std::invalid_argument("clamp side byte must be 0, 1 or 2");
        }
        // Whole finite bounds use integer Scalars: integer input keeps its dtype, Bool gives I64.
        // A float Scalar would promote the result to F32.
        auto whole = [](double value) {
            return std::isfinite(value) && value == std::trunc(value) && value >= -0x1p63 &&
                   value < 0x1p63;
        };
        bool const integral = at::isIntegralType(inputs[0].scalar_type(), true) &&
                              (side == 2 || whole(min_value)) && (side == 1 || whole(max_value));
        auto scalar = [integral](double value) {
            return integral ? c10::Scalar(static_cast<int64_t>(value)) : c10::Scalar(value);
        };
        if (side == 1) {
            return at::clamp_min(inputs[0], scalar(min_value));
        }
        if (side == 2) {
            return at::clamp_max(inputs[0], scalar(max_value));
        }
        return at::clamp(inputs[0], scalar(min_value), scalar(max_value));
    }
    case RecipeId::WhereCond: {
        if (inputs.size() != 3) {
            throw std::invalid_argument("where_cond input count");
        }
        // The workspace refuses a non-Bool condition (Dtype) and operands without a three-way
        // broadcast (Shape) before any value is read; ATen's own errors carry no kind. Three
        // shapes broadcast together exactly when every pair does.
        if (inputs[1].scalar_type() != at::kBool) {
            reject_kind(REFERENCE_KIND_DTYPE, "where_cond condition must be bool");
        }
        require_broadcast(inputs[0], inputs[1]);
        require_broadcast(inputs[0], inputs[2]);
        require_broadcast(inputs[1], inputs[2]);
        return at::where(inputs[1], inputs[0], inputs[2]);
    }
    case RecipeId::LogAddExp:
        return binary(inputs, "logaddexp", [](at::Tensor const& left, at::Tensor const& right) {
            return at::logaddexp(left, right);
        });
    case RecipeId::Maximum:
        return binary(inputs, "maximum", [](at::Tensor const& left, at::Tensor const& right) {
            return at::maximum(left, right);
        });
    case RecipeId::Minimum:
        return binary(inputs, "minimum", [](at::Tensor const& left, at::Tensor const& right) {
            return at::minimum(left, right);
        });
    case RecipeId::IsFinite:
        return unary(inputs, "isfinite", at::isfinite);
    case RecipeId::IsNan:
        return unary(inputs, "isnan", at::isnan);
    case RecipeId::IsInf:
        return unary(inputs, "isinf", at::isinf);
    case RecipeId::CastToF64:
        // F32 -> F64 widening: exact for every finite value, NaN payload preserved.
        require_n(inputs, 1, "cast_f32_to_f64");
        if (inputs[0].scalar_type() != at::kFloat) {
            reject_kind(REFERENCE_KIND_DTYPE, "cast_f32_to_f64 requires an f32 operand");
        }
        return inputs[0].to(at::kDouble);
    case RecipeId::CastToF32:
        // F64 -> F32 narrowing: round to nearest even, overflow to infinity.
        require_n(inputs, 1, "cast_f64_to_f32");
        if (inputs[0].scalar_type() != at::kDouble) {
            reject_kind(REFERENCE_KIND_DTYPE, "cast_f64_to_f32 requires an f64 operand");
        }
        return inputs[0].to(at::kFloat);
    case RecipeId::Remainder: {
        // Floor-quotient remainder (sign of divisor): `at::remainder`, `torch.remainder` and the
        // Python modulo. Not `at::fmod` (case RecipeId::Fmod, truncating quotient, sign of
        // dividend). An integer divisor of zero is an error (ZeroDivisionError); a floating result
        // is ATen's own: remainder(x, 0) is NaN.
        return binary(inputs, "remainder", [](at::Tensor const& left, at::Tensor const& right) {
            if (!at::isFloatingType(at::result_type(left, right))) {
                check_divisor(left, right, "remainder division by zero");
            }
            return at::remainder(left, right);
        });
    }
    case RecipeId::DivFloor: {
        // Floor-quotient division: `at::div(left, right, "floor")` and `torch.floor_divide`. Not
        // `at::div(..., "trunc")` (recipe 100, truncating quotient). A floating zero divisor
        // follows IEEE (`+-inf`, NaN for 0 / 0). Because a rounding mode is given, the derivative
        // is a present zero of each input's dtype, never an absent edge.
        return binary(inputs, "div_floor", [](at::Tensor const& left, at::Tensor const& right) {
            // Bool has no floor kernel; let ATen report its dtype refusal before any content scan.
            at::ScalarType dtype;
            try {
                dtype = at::result_type(left, right);
            } catch (c10::Error const& error) {
                std::string const message = error.what_without_backtrace();
                if (message.find("Promotion for uint16, uint32, uint64 types is not supported") ==
                    0) {
                    note_kind(REFERENCE_KIND_DTYPE);
                }
                throw;
            }
            if (!at::isFloatingType(dtype) && dtype != at::kBool) {
                check_divisor(left, right, "div_floor division by zero");
            }
            try {
                return at::div(left, right, "floor");
            } catch (c10::Error const& error) {
                std::string const message = error.what_without_backtrace();
                if (message.find("ZeroDivisionError") != std::string::npos) {
                    note_kind(REFERENCE_KIND_EXECUTION);
                } else if ((dtype == at::kBool || dtype == at::kUInt16 || dtype == at::kUInt32 ||
                            dtype == at::kUInt64) &&
                           message.find("not implemented") != std::string::npos) {
                    note_kind(REFERENCE_KIND_DTYPE);
                }
                throw;
            }
        });
    }
    case RecipeId::Addcmul: {
        require_n(inputs, 3, "addcmul");
        require_broadcast(inputs[0], inputs[1]);
        require_broadcast(inputs[0], inputs[2]);
        require_broadcast(inputs[1], inputs[2]);
        if (!attributes.empty() && attributes.size() != sizeof(int64_t)) {
            throw std::invalid_argument("addcmul value must be eight little-endian bytes");
        }

        int64_t const value = attributes.empty() ? int64_t{1} : recipes::read_dim(attributes);

        try {
            return at::addcmul(inputs[0], inputs[1], inputs[2], c10::Scalar(value));
        } catch (c10::Error const& error) {
            std::string const message = error.what_without_backtrace();
            auto const dtype = inputs[0].scalar_type();
            if ((dtype == at::kBool || dtype == at::kUInt16 || dtype == at::kUInt32 ||
                 dtype == at::kUInt64) &&
                message.find("not implemented") != std::string::npos) {
                note_kind(REFERENCE_KIND_DTYPE);
            }
            throw;
        }
    }
    case RecipeId::Addcdiv: {
        require_n(inputs, 3, "addcdiv");
        require_broadcast(inputs[0], inputs[1]);
        require_broadcast(inputs[0], inputs[2]);
        require_broadcast(inputs[1], inputs[2]);
        try {
            return at::addcdiv(inputs[0], inputs[1], inputs[2], c10::Scalar(int64_t{1}));
        } catch (c10::Error const& error) {
            std::string const message = error.what_without_backtrace();
            if (message.find("Integer division") != std::string::npos) {
                note_kind(REFERENCE_KIND_DTYPE);
            }
            throw;
        }
    }
    case RecipeId::Lerp: {
        require_n(inputs, 2, "lerp");
        require_broadcast(inputs[0], inputs[1]);
        try {
            return at::lerp(inputs[0], inputs[1], 0.5);
        } catch (c10::Error const& error) {
            std::string const message = error.what_without_backtrace();
            auto const dtype = inputs[0].scalar_type();
            if (dtype != at::kFloat && dtype != at::kDouble && dtype != at::kHalf &&
                dtype != at::kBFloat16 && dtype != at::kComplexFloat &&
                dtype != at::kComplexDouble &&
                message.find("not implemented") != std::string::npos) {
                note_kind(REFERENCE_KIND_DTYPE);
            }
            throw;
        }
    }
    default:
        throw std::invalid_argument("unknown recipe");
    }
}
