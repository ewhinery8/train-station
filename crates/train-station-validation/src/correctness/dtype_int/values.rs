//! Element vectors of the integer matrix: boundary values of every source dtype and the
//! deterministic full-width patterns of the structural families.

use crate::correctness::oracle::int_cast::{Class, FloatFormat, NUMERICS, Numeric};
use crate::correctness::oracle::int_cast_bf16::{BF16, BFLOAT16};
use crate::correctness::oracle::int_cast_c128::C128;
use crate::correctness::oracle::int_cast_f16::{HALF, numeric_or_half};
use crate::correctness::oracle::int_exact::Wide;

/// Garbage written into storage the view does not read (it must never reach a result); a Bool
/// stores 1, the only filler Bool storage allows.
pub(super) const SENTINEL: u8 = 0xA5;

/// The element bytes of an integer or Bool value.
pub(super) fn integer_element(entry: &Numeric, value: Wide) -> Vec<u8> {
    let spec = entry.int_spec().expect("an integer dtype");
    let bytes = value.to_bytes(spec);
    bytes[..entry.width()].to_vec()
}

/// Positive powers of two (exponents) whose neighbours decide an integer limit.
const EXPONENTS: [u32; 9] = [7, 8, 15, 16, 31, 32, 63, 64, 127];

fn float_bits(format: FloatFormat, bits: u64) -> Vec<u8> {
    let width = (format.precision + format.exponent_bits) as usize / 8;
    bits.to_le_bytes()[..width].to_vec()
}

/// 2^`exponent` and its two neighbours, both signs, as bit patterns of `format`.
fn around_power(format: FloatFormat, exponent: u32) -> Vec<Vec<u8>> {
    let bias = (1u64 << (format.exponent_bits - 1)) - 1;
    let field = bias + u64::from(exponent);

    if field >= (1 << format.exponent_bits) - 1 {
        return Vec::new();
    }

    let sign = 1u64 << (format.precision - 1 + format.exponent_bits);
    let power = field << (format.precision - 1);
    [power - 1, power, power + 1]
        .into_iter()
        .flat_map(|bits| [float_bits(format, bits), float_bits(format, bits | sign)])
        .collect()
}

fn float_boundary(format: FloatFormat) -> Vec<Vec<u8>> {
    let from_f64 = |value: f64| -> Vec<u8> {
        if format.precision == 24 {
            (value as f32).to_le_bytes().to_vec()
        } else {
            value.to_le_bytes().to_vec()
        }
    };

    let mut out: Vec<Vec<u8>> = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        0.9,
        -0.9,
        1.0,
        -1.0,
        1.5,
        -1.5,
        2.5,
        127.5,
        -128.9,
        255.5,
        255.9,
        -255.9,
        256.0,
        65535.5,
        4294967295.5,
    ]
    .iter()
    .map(|value| from_f64(*value))
    .collect();

    let exponent_ones = ((1u64 << format.exponent_bits) - 1) << (format.precision - 1);
    let sign = 1u64 << (format.precision - 1 + format.exponent_bits);

    for bits in [
        exponent_ones,
        exponent_ones | sign,
        exponent_ones | 1,
        exponent_ones | (1 << (format.precision - 2)),
        exponent_ones | sign | (1 << (format.precision - 2)),
        exponent_ones - 1,
        (exponent_ones - 1) | sign,
        1,
        sign | 1,
        1 << (format.precision - 1),
    ] {
        out.push(float_bits(format, bits));
    }

    for exponent in EXPONENTS.into_iter().chain([128]) {
        out.extend(around_power(format, exponent));
    }

    out
}

/// Binary16 boundary patterns, written from the field layout (1 sign, 5 exponent, 10 fraction
/// bits, bias 15): signed zeros, the subnormal edges, the smallest normal, the values the
/// integer limits and fractions decide, the greatest finite value with its neighbour below,
/// both infinities and NaNs of both signs, quiet and with a low or high payload.
const HALF_PATTERNS: [u16; 27] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0xB800, 0x3B33, 0xBB33, 0x3C00, 0xBC00,
    0x3E00, 0xBE00, 0x4100, 0x57F8, 0xD807, 0x5BFC, 0x5BFE, 0xDBFE, 0x7BFE, 0x7BFF, 0xFBFF, 0x7C00,
    0xFC00, 0x7C01, 0x7E00,
];

/// More NaNs: negative quiet, negative low payload, the all-ones pattern and a payload that
/// is not the quiet bit alone.
const HALF_NANS: [u16; 4] = [0xFE00, 0xFC01, 0x7DFF, 0xFFFF];

/// The powers of two whose neighbours decide an integer limit a half can reach (2^7, 2^8,
/// 2^15; 2^16 is already infinity) as exponent fields, 1.0 and 2.0 for the Bool rows.
const HALF_POWER_FIELDS: [u16; 5] = [15, 16, 22, 23, 30];

fn half_boundary() -> Vec<Vec<u8>> {
    let mut patterns: Vec<u16> = HALF_PATTERNS.into_iter().chain(HALF_NANS).collect();
    for field in HALF_POWER_FIELDS {
        let power = field << 10;
        for bits in [power - 1, power, power + 1] {
            patterns.push(bits);
            patterns.push(bits | 0x8000);
        }
    }

    patterns
        .into_iter()
        .map(|bits| bits.to_le_bytes().to_vec())
        .collect()
}

/// Bfloat16 boundary patterns, written from the field layout (1 sign, 8 exponent, 7 fraction
/// bits, bias 127): signed zeros, the subnormal edges (2^-133 and the greatest subnormal), the
/// smallest normal, the fractions below and above 1 (0.5, 0.9, 0.996, 1.008, 1.5, 2.5), the
/// greatest finite value with its neighbour below, both infinities and NaNs of both signs,
/// quiet and with a low or high payload.
const BF16_PATTERNS: [u16; 31] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, 0x3F00, 0xBF00, 0x3F66, 0xBF66,
    0x3F7F, 0xBF7F, 0x3F81, 0xBF81, 0x3FC0, 0xBFC0, 0x4020, 0xC020, 0x7F7E, 0x7F7F, 0xFF7F, 0xFF7E,
    0x7F80, 0xFF80, 0x7F81, 0xFF81, 0x7FC0, 0xFFC0, 0x7FBF,
];

/// More NaNs: the all-ones pattern and the largest payload of a positive NaN.
const BF16_NANS: [u16; 2] = [0xFFFF, 0x7FFF];

/// The powers of two (exponents) whose neighbours decide a limit a bfloat16 can reach: 2^0
/// and 2^1 for the Bool rows, every integer width up to 2^127, the I128 limit; 2^128 is
/// already infinity.
const BF16_POWERS: [u32; 11] = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127];

fn bf16_boundary() -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = BF16_PATTERNS
        .into_iter()
        .chain(BF16_NANS)
        .map(|bits| bits.to_le_bytes().to_vec())
        .collect();
    for exponent in BF16_POWERS {
        out.extend(around_power(BFLOAT16, exponent));
    }

    out
}

/// Imaginary parts that no integer target may look at, as F32 patterns: both zeros, a quiet NaN,
/// both infinities, the greatest finite value and the smallest subnormal.
const C64_IMAGINARY_PARTS: [u32; 7] = [
    0x0000_0000,
    0x8000_0000,
    0x7FC0_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x7F7F_FFFF,
    0x0000_0001,
];

/// The real parts whose truth value Bool decides together with the imaginary part: both zeros,
/// the smallest subnormal, one half, one, minus one, two, a quiet NaN and an infinity.
const C64_BOOL_REAL_PARTS: [u32; 9] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x3F00_0000,
    0x3F80_0000,
    0xBF80_0000,
    0x4000_0000,
    0x7FC0_0000,
    0x7F80_0000,
];

/// The imaginary parts beside them: the zeros, the smallest subnormal, one half, one, two, NaN
/// and an infinity.
const C64_BOOL_IMAGINARY_PARTS: [u32; 8] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x3F00_0000,
    0x3F80_0000,
    0x4000_0000,
    0x7FC0_0000,
    0xFF80_0000,
];

fn complex_element(real: u32, imaginary: u32) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// A C64 element for each F32 boundary value as the real part against every imaginary part of
/// `C64_IMAGINARY_PARTS` (the integer targets must ignore the imaginary part, so each real
/// boundary is paired with all of them), then the zeros, halves, ones and non-finite values of
/// both components that Bool reads together.
fn c64_boundary() -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = boundary("f32")
        .into_iter()
        .flat_map(|real| {
            let real = u32::from_le_bytes(real.try_into().expect("an F32 element"));
            C64_IMAGINARY_PARTS
                .into_iter()
                .map(move |imaginary| complex_element(real, imaginary))
        })
        .collect();

    for real in C64_BOOL_REAL_PARTS {
        for imaginary in C64_BOOL_IMAGINARY_PARTS {
            out.push(complex_element(real, imaginary));
        }
    }

    out
}

/// Imaginary parts of a C128 that no integer target may look at, as F64 patterns: both zeros, a
/// quiet NaN, both infinities, the greatest finite value, the smallest subnormal and 1e300 (an
/// F64 magnitude no F32 reaches).
const C128_IMAGINARY_PARTS: [u64; 8] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x7FF8_0000_0000_0000,
    0x7FF0_0000_0000_0000,
    0xFFF0_0000_0000_0000,
    0x7FEF_FFFF_FFFF_FFFF,
    0x0000_0000_0000_0001,
    0x7E37_E43C_8800_759C,
];

/// Real parts only an F64 holds, beside the F64 boundary vector: the greatest fraction
/// (2^52 - 0.5), 2^53 and the first whole numbers beyond it (2^53 + 2 and its negative, a
/// spacing no F32 has), the greatest F64 below 2^63, I64's least value, and 1e300 with its
/// negative.
const C128_REAL_ONLY_F64: [f64; 8] = [
    4_503_599_627_370_495.5,
    9_007_199_254_740_992.0,
    9_007_199_254_740_994.0,
    -9_007_199_254_740_994.0,
    9_223_372_036_854_774_784.0,
    -9_223_372_036_854_775_808.0,
    1e300,
    -1e300,
];

/// The real parts whose truth value Bool decides together with the imaginary part, as F64
/// patterns: both zeros, the smallest subnormal, one half, one, minus one, two, a quiet NaN and an
/// infinity.
const C128_BOOL_REAL_PARTS: [u64; 9] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x3FE0_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0xBFF0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x7FF8_0000_0000_0000,
    0x7FF0_0000_0000_0000,
];

/// The imaginary parts beside them: the zeros, the smallest subnormal, one half, one, two, NaN
/// and an infinity.
const C128_BOOL_IMAGINARY_PARTS: [u64; 8] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x3FE0_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x7FF8_0000_0000_0000,
    0xFFF0_0000_0000_0000,
];

fn c128_element(real: &[u8], imaginary: &[u8]) -> Vec<u8> {
    [real, imaginary].concat()
}

/// A C128 element for each F64 boundary value (and each real part only an F64 holds) as the real
/// part against every imaginary part of `C128_IMAGINARY_PARTS` (the integer targets must ignore
/// the imaginary part, so each real boundary is paired with all of them), then the zeros, halves,
/// ones and non-finite values of both components that Bool reads together.
fn c128_boundary() -> Vec<Vec<u8>> {
    let extra = C128_REAL_ONLY_F64
        .into_iter()
        .map(|value| value.to_le_bytes().to_vec());
    let mut out: Vec<Vec<u8>> = boundary("f64")
        .into_iter()
        .chain(extra)
        .flat_map(|real| {
            C128_IMAGINARY_PARTS
                .into_iter()
                .map(move |imaginary| c128_element(&real, &imaginary.to_le_bytes()))
        })
        .collect();

    for real in C128_BOOL_REAL_PARTS {
        for imaginary in C128_BOOL_IMAGINARY_PARTS {
            out.push(c128_element(&real.to_le_bytes(), &imaginary.to_le_bytes()));
        }
    }

    out
}

fn integer_boundary(entry: &Numeric) -> Vec<Vec<u8>> {
    let spec = entry.int_spec().expect("an integer dtype");
    let mut values = vec![
        Wide::ZERO,
        Wide::from_u128(1),
        Wide::from_u128(2),
        Wide::from_i128(-1),
        Wide::from_i128(-2),
        Wide::min_of(spec),
        Wide::min_of(spec).add(Wide::from_u128(1)),
        Wide::max_of(spec),
        Wide::max_of(spec).sub(Wide::from_u128(1)),
    ];

    for target in NUMERICS.iter().filter_map(Numeric::int_spec) {
        let (low, high) = (Wide::min_of(target), Wide::max_of(target));
        for value in [
            low.sub(Wide::from_u128(1)),
            low,
            high,
            high.add(Wide::from_u128(1)),
        ] {
            values.push(value);
        }
    }

    values.retain(|value| value.fits(spec));
    values
        .into_iter()
        .map(|value| integer_element(entry, value))
        .collect()
}

/// Boundary elements of a source dtype, in a fixed order without repeats: limits, the limits
/// of every other dtype that the source can hold, and for floats the values around each power
/// of two that decides an integer limit, fractions, signed zeros, infinities and NaNs.
pub(super) fn boundary(dtype: &str) -> Vec<Vec<u8>> {
    let entry = numeric_or_half(dtype);
    let values = match entry.class {
        Class::Bool => vec![vec![0], vec![1]],
        Class::Int(_) => integer_boundary(entry),
        Class::Float(_) if entry.name == HALF.name => half_boundary(),
        Class::Float(_) if entry.name == BF16.name => bf16_boundary(),
        Class::Float(format) => float_boundary(format),
        Class::Complex(_) if entry.name == C128.name => c128_boundary(),
        Class::Complex(_) => c64_boundary(),
    };

    let mut seen = std::collections::HashSet::new();
    values
        .into_iter()
        .filter(|value| seen.insert(value.clone()))
        .collect()
}

/// `count` distinct-looking elements of `dtype` that fill every byte of the width.
pub(super) fn pattern(dtype: &str, count: usize, seed: u64) -> Vec<Vec<u8>> {
    let entry = numeric_or_half(dtype);
    (0..count as u64)
        .map(|index| {
            if matches!(entry.class, Class::Bool) {
                return vec![u8::from((index * 5 + seed).is_multiple_of(3))];
            }

            let low = (index + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
            let high = low.rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ index;
            let mut bytes = [low.to_le_bytes(), high.to_le_bytes()].concat();
            bytes.truncate(entry.width());
            bytes
        })
        .collect()
}

#[cfg(test)]
mod tests;
