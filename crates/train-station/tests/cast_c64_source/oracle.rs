//! Independent expectations of a cast from a C64 source. Each is written from the binary32
//! field layout (a C64 element is two F32 components), exact value arithmetic and the documented
//! `CastMode` rules, never by calling `cast`. Every real, integer and half target reads the real
//! component only; Bool reads both; C128 widens each component.
use train_station::CastMode;

use super::Limits;
use super::half::{BFLOAT16, BINARY16};

/// One source element as the bit patterns of its two F32 components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Lane {
    pub(super) re: u32,
    pub(super) im: u32,
}

/// An integer result as a sign and a magnitude, so a 128-bit lane above `i128::MAX` (an F32
/// value reaches 3.40e38, above `i128::MAX` and below `u128::MAX`) is exact. Zero is never
/// negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Int {
    Negative(u128),
    Positive(u128),
}

impl Int {
    pub(super) fn of(negative: bool, magnitude: u128) -> Self {
        if negative && magnitude != 0 {
            Self::Negative(magnitude)
        } else {
            Self::Positive(magnitude)
        }
    }
}

const FRACTION: u32 = 23;
const BIAS: i32 = 127;
const EXPONENT_ONES: u32 = 0xff;

/// The exact value of a binary32 pattern, from its sign, exponent and fraction fields (a NaN
/// stays a NaN; every binary32 value is exact in F64).
pub(super) fn value(bits: u32) -> f64 {
    let field = (bits >> FRACTION) & EXPONENT_ONES;
    let fraction = f64::from(bits & ((1 << FRACTION) - 1));
    let magnitude = if field == EXPONENT_ONES {
        if fraction == 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if field == 0 {
        fraction * 2f64.powi(1 - BIAS - FRACTION as i32)
    } else {
        (f64::from(1u32 << FRACTION) + fraction) * 2f64.powi(field as i32 - BIAS - FRACTION as i32)
    };

    if bits >> 31 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// The pattern of a value binary32 holds exactly.
pub(super) fn exact(value: f64) -> u32 {
    let sign = if value.is_sign_negative() { 1 << 31 } else { 0 };
    if value == 0.0 {
        return sign;
    }

    let exponent = (((value.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023).max(1 - BIAS);
    let units = value.abs() / 2f64.powi(exponent - FRACTION as i32);

    assert_eq!(units, units.trunc(), "{value} is not exact in binary32");
    assert!(exponent <= BIAS, "{value} is beyond the binary32 range");

    let units = units as u32;
    let bits = if exponent == 1 - BIAS && units < (1 << FRACTION) {
        units
    } else {
        (((exponent + BIAS) as u32) << FRACTION) | (units - (1 << FRACTION))
    };

    sign | bits
}

/// The F32 a real component converts to, as a value (a NaN stays a NaN).
pub(super) fn to_f32(bits: u32) -> f32 {
    value(bits) as f32
}

/// The binary16 value of a component: rounded to nearest, ties to even, once, from the exact
/// value, overflowing to infinity from 65520.
pub(super) fn to_binary16(bits: u32) -> f32 {
    BINARY16.round_f64(value(bits)) as f32
}

/// The bfloat16 value of a component, rounded once the same way, overflowing to infinity from
/// 2^128 - 2^119.
pub(super) fn to_bfloat16(bits: u32) -> f32 {
    BFLOAT16.round_f64(value(bits)) as f32
}

/// The F64 bits a component widens to: the value, and for a NaN the sign and the top payload
/// bits in place with the quiet bit set (a widening quiets a signaling NaN).
pub(super) fn widen(bits: u32) -> u64 {
    let widened = value(bits);
    if widened.is_nan() {
        let sign = u64::from(bits >> 31) << 63;
        let payload = u64::from(bits & ((1 << FRACTION) - 1)) << 29;
        sign | (0x7ffu64 << 52) | (1 << 51) | payload
    } else {
        widened.to_bits()
    }
}

/// An F64 pattern with the quiet bit of a NaN set, so two NaNs compare by sign and payload.
pub(super) fn quieted(bits: u64) -> u64 {
    if f64::from_bits(bits).is_nan() {
        bits | (1 << 51)
    } else {
        bits
    }
}

/// Bit equality, except that any NaN equals any NaN (a payload is not part of the contract for
/// a real target).
pub(super) fn same_f32(actual: f32, expected: f32) -> bool {
    if expected.is_nan() {
        actual.is_nan()
    } else {
        actual.to_bits() == expected.to_bits()
    }
}

pub(super) fn same_f64(actual: f64, expected: f64) -> bool {
    if expected.is_nan() {
        actual.is_nan()
    } else {
        actual.to_bits() == expected.to_bits()
    }
}

/// The Bool of a lane, or `None` when the mode rejects it. A lane is true when either component
/// is nonzero (a NaN is nonzero); Exact accepts only 0 and 1 with a zero imaginary part.
pub(super) fn to_bool(lane: Lane, mode: CastMode) -> Option<bool> {
    let (real, imaginary) = (value(lane.re), value(lane.im));
    match mode {
        CastMode::Exact if imaginary == 0.0 && real == 0.0 => Some(false),
        CastMode::Exact if imaginary == 0.0 && real == 1.0 => Some(true),
        CastMode::Exact => None,
        CastMode::Truncate | CastMode::Saturate => Some(real != 0.0 || imaginary != 0.0),
    }
}

/// The integer of a lane within `limits`, or `None` when the mode rejects it. Only the real
/// component is read: the imaginary one, whatever it is, never changes the answer. Every finite
/// binary32 magnitude is below 2^128, so its integer part is exact in `u128`.
pub(super) fn to_integer(lane: Lane, mode: CastMode, limits: Limits) -> Option<Int> {
    let number = value(lane.re);
    let negative = number.is_sign_negative();
    let ceiling = |negative: bool| {
        if negative { limits.below } else { limits.above }
    };

    if mode == CastMode::Saturate {
        let magnitude = if number.is_nan() {
            return Some(Int::of(false, 0));
        } else if number.is_infinite() {
            u128::MAX
        } else {
            number.abs().trunc() as u128
        };
        return Some(Int::of(negative, magnitude.min(ceiling(negative))));
    }

    if !number.is_finite() || (mode == CastMode::Exact && number.fract() != 0.0) {
        return None;
    }

    let magnitude = number.abs().trunc() as u128;
    let result = Int::of(negative, magnitude);
    let limit = ceiling(matches!(result, Int::Negative(_)));

    (magnitude <= limit).then_some(result)
}
