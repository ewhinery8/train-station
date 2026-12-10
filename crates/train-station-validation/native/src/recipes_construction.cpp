// Native shape/dtype/distribution oracle. Its explicit local MT19937 generator deliberately
// differs from SplitMix; sampling payload parity uses identical imported downstream tensors.
#include "dtype_map.hpp"
#include "recipes.hpp"
#include <ATen/CPUGeneratorImpl.h>
#include <c10/util/complex.h>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace {
at::ScalarType construction_dtype(uint64_t code) {
    if (code == 0) {
        return at::kFloat;
    }
    if (code > UINT32_MAX || code == REFERENCE_DTYPE_F32) {
        throw std::invalid_argument("invalid construction dtype");
    }
    // Dispatch ATen's exact overload on every representable dtype. Restricting this adapter
    // to candidate output dtypes would hide native answers from the acceptance probes.
    return dtype_info(static_cast<uint32_t>(code)).type;
}

// Word 5 holds the output ABI dtype code and zero is the one I64 spelling. ATen dispatches
// the exact randint/randperm output domain, including real floating outputs and Bool randint.
// 128-bit codes are ReferenceUnsupported through dtype_info.
at::ScalarType integer_construction_dtype(uint64_t code, bool) {
    if (code == 0) {
        return at::kLong;
    }
    if (code > UINT32_MAX || code == REFERENCE_DTYPE_I64) {
        throw std::invalid_argument("invalid integer construction dtype");
    }
    // ATen decides the domain. A dtype it does not dispatch raises c10::Error, which the probe
    // records as a refusal; 128-bit codes stay ReferenceUnsupported through dtype_info.
    return dtype_info(static_cast<uint32_t>(code)).type;
}

// Typed arange wire (64 bytes, little endian): tag u32 (1) | source code u32 | target code u32
// (0: no dtype option) | placement u32 | start, end, step as 16-byte canonical widenings.
// Source codes are the ABI dtype codes. LibTorch has no 128-bit scalar, so those sources and
// targets are ReferenceUnsupported; an unregistered device has no native analogue either.
uint64_t payload_low(std::vector<uint8_t> const& attributes, size_t index, bool sign_extended) {
    uint64_t words[2];
    std::memcpy(words, attributes.data() + 16 + index * 16, 16);
    uint64_t high = sign_extended && (words[0] >> 63) != 0 ? ~uint64_t{0} : uint64_t{0};
    if (words[1] != high)
        throw std::invalid_argument("typed arange payload is not canonical");
    return words[0];
}

at::Scalar typed_scalar(uint32_t source, std::vector<uint8_t> const& attributes, size_t index) {
    switch (source) {
    case REFERENCE_DTYPE_I8:
    case REFERENCE_DTYPE_I16:
    case REFERENCE_DTYPE_I32:
    case REFERENCE_DTYPE_I64:
        return at::Scalar(static_cast<int64_t>(payload_low(attributes, index, true)));
    case REFERENCE_DTYPE_U8:
    case REFERENCE_DTYPE_U16:
    case REFERENCE_DTYPE_U32:
    case REFERENCE_DTYPE_U64:
        return at::Scalar(payload_low(attributes, index, false));
    case REFERENCE_DTYPE_F16:
        return at::Scalar(static_cast<double>(static_cast<float>(
            c10::Half(static_cast<uint16_t>(payload_low(attributes, index, false)),
                      c10::Half::from_bits()))));
    case REFERENCE_DTYPE_BF16:
        return at::Scalar(static_cast<double>(static_cast<float>(
            c10::BFloat16(static_cast<uint16_t>(payload_low(attributes, index, false)),
                          c10::BFloat16::from_bits()))));
    case REFERENCE_DTYPE_F32: {
        uint32_t bits = static_cast<uint32_t>(payload_low(attributes, index, false));
        float value;
        std::memcpy(&value, &bits, 4);
        return at::Scalar(static_cast<double>(value));
    }
    case REFERENCE_DTYPE_F64: {
        uint64_t bits = payload_low(attributes, index, false);
        double value;
        std::memcpy(&value, &bits, 8);
        return at::Scalar(value);
    }
    case REFERENCE_DTYPE_BOOL:
        return at::Scalar(static_cast<int64_t>(payload_low(attributes, index, false)));
    case REFERENCE_DTYPE_C64:
    case REFERENCE_DTYPE_C128:
        return at::Scalar(static_cast<double>(payload_low(attributes, index, false)));
    default:
        dtype_info(source); // 128-bit integers: ReferenceUnsupported; anything else: invalid.
        throw std::invalid_argument("typed arange source dtype");
    }
}

at::Tensor typed_arange(std::vector<uint8_t> const& attributes) {
    uint32_t head[4];
    std::memcpy(head, attributes.data(), 16);
    if (head[0] != 1)
        throw std::invalid_argument("typed arange tag");
    if (head[3] > 2)
        throw std::invalid_argument("typed arange placement");
    if (head[3] == 2)
        throw ReferenceUnsupported("an unregistered device has no native analogue");
    auto start = typed_scalar(head[1], attributes, 0);
    auto end = typed_scalar(head[1], attributes, 1);
    auto step = typed_scalar(head[1], attributes, 2);
    auto options = at::TensorOptions();
    if (head[2] != 0)
        options = options.dtype(dtype_info(head[2]).type);
    // ATen refuses a zero or nonfinite step, a wrong-direction range, a bound a dtype cannot hold
    // and a count overflow with c10::Error; the candidate's value refusals are Shape errors.
    try {
        return at::arange(start, end, step, options);
    } catch (c10::Error const&) {
        note_kind(REFERENCE_KIND_SHAPE);
        throw;
    }
}

// The specimen table is independent of the candidate conversion path and its byte oracle.
at::Scalar constant_scalar(uint32_t code, uint64_t specimen) {
    if (specimen == 0) {
        return at::Scalar(int64_t{1});
    }
    switch (code) {
    case REFERENCE_DTYPE_BOOL:
        return at::Scalar(specimen != 1);
    case REFERENCE_DTYPE_I8:
        return at::Scalar(specimen == 1 ? int64_t{INT8_MIN} : int64_t{2});
    case REFERENCE_DTYPE_I16:
        return at::Scalar(specimen == 1 ? int64_t{INT16_MIN} : int64_t{2});
    case REFERENCE_DTYPE_I32:
        return at::Scalar(specimen == 1 ? int64_t{INT32_MIN} : int64_t{2});
    case REFERENCE_DTYPE_I64:
        return at::Scalar(specimen == 1 ? int64_t{INT64_MIN} : int64_t{2});
    case REFERENCE_DTYPE_U8:
        return at::Scalar(specimen == 1 ? uint64_t{UINT8_MAX} : uint64_t{2});
    case REFERENCE_DTYPE_U16:
        return at::Scalar(specimen == 1 ? uint64_t{UINT16_MAX} : uint64_t{2});
    case REFERENCE_DTYPE_U32:
        return at::Scalar(specimen == 1 ? uint64_t{UINT32_MAX} : uint64_t{2});
    case REFERENCE_DTYPE_U64:
        return at::Scalar(specimen == 1 ? uint64_t{UINT64_MAX} : uint64_t{2});
    default: {
        const uint64_t bits =
            specimen == 1 ? uint64_t{0x8000000000000000} : uint64_t{0x7ff8000000000000};
        double real;
        std::memcpy(&real, &bits, sizeof(real));
        if (code == REFERENCE_DTYPE_C64 || code == REFERENCE_DTYPE_C128) {
            return at::Scalar(c10::complex<double>(real, specimen == 1 ? -2.5 : 0.0));
        }
        return at::Scalar(real);
    }
    }
}
} // namespace

at::Tensor run_constant_recipe(RecipeId recipe_id, std::vector<at::Tensor> const& inputs,
                               std::vector<uint8_t> const& attributes) {
    if (attributes.size() != 48) {
        throw std::invalid_argument("typed constant attributes require 48 bytes");
    }
    uint64_t words[6];
    std::memcpy(words, attributes.data(), sizeof(words));
    if ((words[0] != 0 && words[0] != 1 && words[0] != 17) || words[1] > UINT32_MAX ||
        words[2] > 2 || words[3] != 0 || words[4] != 0 || words[5] != 0 ||
        (recipe_id == RecipeId::Ones && words[2] != 0)) {
        throw std::invalid_argument("invalid typed constant attributes");
    }
    const uint32_t code = static_cast<uint32_t>(words[1]);
    const auto dtype = dtype_info(code).type;
    const int64_t count = static_cast<int64_t>(words[0]);
    const auto scalar = constant_scalar(code, words[2]);

    if (recipe_id == RecipeId::Fill) {
        if (inputs.size() != 1 || inputs[0].scalar_type() != dtype || inputs[0].dim() != 1 ||
            inputs[0].size(0) != count) {
            throw std::invalid_argument("typed fill destination disagrees with attributes");
        }
        return inputs[0].clone().fill_(scalar);
    }
    if (!inputs.empty()) {
        throw std::invalid_argument("typed constant constructors have no inputs");
    }
    const auto options = at::TensorOptions().dtype(dtype);
    if (recipe_id == RecipeId::Ones) {
        return at::ones({count}, options);
    }
    if (recipe_id == RecipeId::Full) {
        return at::full({count}, scalar, options);
    }
    throw std::invalid_argument("unknown typed constant recipe");
}

at::Tensor run_allocation_recipe(RecipeId recipe_id, std::vector<at::Tensor> const& inputs,
                                 std::vector<uint8_t> const& attributes) {
    if (attributes.size() != 48) {
        throw std::invalid_argument("allocation attributes require 48 bytes");
    }
    uint64_t words[6];
    std::memcpy(words, attributes.data(), sizeof(words));
    if (words[0] > 6 || words[1] > UINT32_MAX || words[2] > 2 || words[3] != 0 || words[4] != 0 ||
        words[5] != 0 || (recipe_id != RecipeId::FullLike && words[2] != 0)) {
        throw std::invalid_argument("invalid allocation attributes");
    }
    const uint32_t code = static_cast<uint32_t>(words[1]);
    const auto dtype = dtype_info(code).type;
    std::vector<int64_t> shape;
    switch (words[0]) {
    case 0:
        shape = {};
        break;
    case 1:
        shape = {0};
        break;
    case 2:
        shape = {1};
        break;
    case 4:
    case 6:
        shape = {17, 2};
        break;
    default:
        shape = {17};
        break;
    }
    at::Tensor output;
    if (recipe_id == RecipeId::Empty) {
        if (!inputs.empty()) {
            throw std::invalid_argument("empty constructor has no inputs");
        }
        output = at::empty(shape, at::TensorOptions().dtype(dtype));
    } else {
        if (inputs.size() != 1 || inputs[0].scalar_type() != dtype ||
            inputs[0].sizes().vec() != shape) {
            throw std::invalid_argument("allocation template disagrees with attributes");
        }
        const auto& source = inputs[0];
        // S17.00e keeps contiguous outputs; preserve_format is an accepted layout DIV.
        switch (recipe_id) {
        case RecipeId::EmptyLike:
            output = at::empty_like(source, {}, at::MemoryFormat::Contiguous);
            break;
        case RecipeId::ZerosLike:
            output = at::zeros_like(source, {}, at::MemoryFormat::Contiguous);
            break;
        case RecipeId::OnesLike:
            output = at::ones_like(source, {}, at::MemoryFormat::Contiguous);
            break;
        case RecipeId::FullLike:
            output = at::full_like(source, constant_scalar(code, words[2]), {},
                                   at::MemoryFormat::Contiguous);
            break;
        default:
            throw std::invalid_argument("unknown allocation recipe");
        }
    }
    if ((!inputs.empty() && output.device() != inputs[0].device()) ||
        output.scalar_type() != dtype || output.sizes().vec() != shape || !output.is_contiguous() ||
        output.requires_grad()) {
        throw std::invalid_argument("allocation output metadata or detachment");
    }
    if (recipe_id == RecipeId::Empty || recipe_id == RecipeId::EmptyLike) {
        // Unspecified raw contents must never cross the oracle ABI.
        output.fill_(1);
    }
    return output;
}

at::Tensor run_construction_recipe(RecipeId recipe_id, std::vector<uint8_t> const& attributes) {
    if (recipe_id == RecipeId::Arange && attributes.size() == 64)
        return typed_arange(attributes);
    if (attributes.size() != 48)
        throw std::invalid_argument("construction attributes require 48 bytes");
    uint64_t words[6];
    std::memcpy(words, attributes.data(), 48);
    int64_t element_count = static_cast<int64_t>(words[0]);
    auto float_word = [&](size_t index) {
        uint32_t bits = static_cast<uint32_t>(words[index]);
        float value;
        std::memcpy(&value, &bits, 4);
        return value;
    };
    if (recipe_id == RecipeId::Arange)
        return at::arange(static_cast<int64_t>(words[3]), static_cast<int64_t>(words[4]),
                          static_cast<int64_t>(words[5]), at::TensorOptions().dtype(at::kLong));
    const auto real_dtype = recipe_id == RecipeId::Linspace || recipe_id == RecipeId::Uniform ||
                                    recipe_id == RecipeId::Normal
                                ? construction_dtype(words[5])
                                : at::kFloat;
    if (recipe_id == RecipeId::Linspace) {
        // ATen refuses a negative step count (the wire's unsigned count above i64::MAX arrives
        // negative) and a count whose storage cannot be sized with c10::Error: shared Shape kind.
        try {
            return at::linspace(float_word(3), float_word(4), element_count,
                                at::TensorOptions().dtype(real_dtype));
        } catch (c10::Error const&) {
            note_kind(REFERENCE_KIND_SHAPE);
            throw;
        } catch (std::runtime_error const& error) {
            std::string_view const message(error.what());
            if (message.starts_with("value cannot be converted to type ") &&
                message.ends_with(" without overflow")) {
                note_kind(REFERENCE_KIND_SHAPE);
                TORCH_CHECK(false, error.what());
            }
            throw;
        }
    }
    auto generator = at::detail::createCPUGenerator(words[1] ^ words[2]);
    if (recipe_id == RecipeId::Uniform) {
        // ATen refuses a negative count, an unsizable storage and `from`/`to` outside the output
        // range or with `from > to` or a span above the dtype max (a NaN fails each bound) with
        // c10::Error: shared Shape kind. The counter is folded into the seed above, never checked.
        try {
            return at::empty({element_count}, real_dtype)
                .uniform_(float_word(3), static_cast<double>(float_word(3)) + float_word(4),
                          generator);
        } catch (c10::Error const&) {
            note_kind(REFERENCE_KIND_SHAPE);
            throw;
        }
    }
    if (recipe_id == RecipeId::Normal) {
        // ATen refuses a negative or NaN `std` (`std >= 0`), a negative count and an unsizable
        // storage with c10::Error: shared Shape kind. A NaN or infinite mean and an infinite `std`
        // are accepted and the counter is folded into the seed above, never checked.
        try {
            return at::normal(float_word(3), float_word(4), {element_count}, generator,
                              at::TensorOptions().dtype(real_dtype));
        } catch (c10::Error const&) {
            note_kind(REFERENCE_KIND_SHAPE);
            throw;
        }
    }
    if (recipe_id == RecipeId::Randint) {
        // ATen refuses `from >= to` (checked before an empty output returns), a negative count and
        // an unsizable storage with c10::Error: shared Shape kind. The counter is folded into the
        // seed above, never checked, and the reduction of a random word by a plain `%` is biased.
        try {
            return at::randint(
                static_cast<int64_t>(words[3]), static_cast<int64_t>(words[4]), {element_count},
                generator, at::TensorOptions().dtype(integer_construction_dtype(words[5], false)));
        } catch (c10::Error const&) {
            note_kind(REFERENCE_KIND_SHAPE);
            throw;
        }
    }
    if (recipe_id == RecipeId::Randperm) {
        // ATen refuses a negative count (the wire's unsigned count above i64::MAX arrives negative)
        // and an unsizable storage with c10::Error: shared Shape kind. The counter is folded into
        // the seed above, never checked, and its shuffle is a different 32-bit-`%` Fisher-Yates:
        // a valid permutation of `0..n` with other values.
        try {
            return at::randperm(
                element_count, generator,
                at::TensorOptions().dtype(integer_construction_dtype(words[5], true)));
        } catch (c10::Error const&) {
            note_kind(REFERENCE_KIND_SHAPE);
            throw;
        } catch (std::runtime_error const& error) {
            // ATen's scalar conversion for the highest index throws std::runtime_error.
            std::string_view const message(error.what());
            if (message.starts_with("value cannot be converted to type ") &&
                message.ends_with(" without overflow")) {
                note_kind(REFERENCE_KIND_SHAPE);
                TORCH_CHECK(false, error.what());
            }
            throw;
        }
    }
    throw std::invalid_argument("unknown construction recipe");
}
