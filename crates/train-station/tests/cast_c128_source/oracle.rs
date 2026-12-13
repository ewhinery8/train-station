//! Independent expectations of a cast from a C128 source. A C128 element is two F64 components:
//! each expectation is written from the binary64 field layout, exact value arithmetic and the
//! documented `CastMode` rules, never by calling `cast` or the library's encoders. Every real,
//! integer and half target reads the real component only; Bool reads both; C64 narrows each
//! component on its own.
use train_station::CastMode;

use super::Limits;
use super::half::{BFLOAT16, BINARY16};

/// One source element as the bit patterns of its two F64 components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Lane {
    pub(super) re: u64,
    pub(super) im: u64,
}

/// An integer result as a sign and a magnitude, so a 128-bit lane above `i128::MAX` is exact.
/// Zero is never negative.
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

const FRACTION: u32 = 52;
const SINGLE_FRACTION: u32 = 23;
const SINGLE_BIAS: i32 = 127;
const QUIET_F32: u32 = 1 << 22;

/// Beyond this magnitude no finite F64 integer part fits a `u128`.
const TWO_POW_128: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;

/// The value of a binary64 pattern (a reinterpretation of the stored bits; a NaN stays a NaN).
pub(super) fn value(bits: u64) -> f64 {
    f64::from_bits(bits)
}

/// `value` rounded to binary32 once, to nearest with ties to even, from the exact F64 value:
/// the same field arithmetic as the half formats (`half::Format::round_f64`) with a 23-bit
/// fraction and bias 127, overflowing to infinity from 2^128 - 2^103. A NaN stays a NaN.
pub(super) fn round_binary32(value: f64) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }

    let magnitude = value.abs();
    let exponent = (((magnitude.to_bits() >> FRACTION) & 0x7ff) as i32 - 1023).max(1 - SINGLE_BIAS);
    let quantum = 2f64.powi(exponent - SINGLE_FRACTION as i32);
    let scaled = magnitude / quantum;
    let floor = scaled.floor();
    let tie_to_even = scaled - floor == 0.5 && floor % 2.0 == 0.0;
    let units = if scaled - floor > 0.5 || (scaled - floor == 0.5 && !tie_to_even) {
        floor + 1.0
    } else {
        floor
    };
    let rounded = units * quantum;
    let rounded = if rounded >= 2f64.powi(SINGLE_BIAS + 1) {
        f64::INFINITY
    } else {
        rounded
    };

    if value < 0.0 { -rounded } else { rounded }
}

/// The F32 a real component converts to (a NaN stays a NaN).
pub(super) fn to_f32(bits: u64) -> f32 {
    round_binary32(value(bits)) as f32
}

/// The binary16 value of a component: rounded to nearest, ties to even, once, from the exact
/// F64 value, overflowing to infinity from 65520.
pub(super) fn to_binary16(bits: u64) -> f32 {
    BINARY16.round_f64(value(bits)) as f32
}

/// The bfloat16 value of a component, rounded once the same way, overflowing to infinity from
/// 2^128 - 2^119.
pub(super) fn to_bfloat16(bits: u64) -> f32 {
    BFLOAT16.round_f64(value(bits)) as f32
}

/// The F32 pattern a component narrows to for a C64 target: the value rounded once, and for a
/// NaN the sign and the top payload bits in place with the quiet bit set.
pub(super) fn narrow(bits: u64) -> u32 {
    if value(bits).is_nan() {
        let sign = ((bits >> 63) as u32) << 31;
        let payload = ((bits & ((1 << FRACTION) - 1)) >> (FRACTION - SINGLE_FRACTION)) as u32;
        sign | (0xff << SINGLE_FRACTION) | QUIET_F32 | payload
    } else {
        // The rounded value is a binary32 value, so this conversion is exact.
        (round_binary32(value(bits)) as f32).to_bits()
    }
}

/// An F32 pattern with the quiet bit of a NaN set, so two NaNs compare by sign and payload.
pub(super) fn quieted(bits: u32) -> u32 {
    if f32::from_bits(bits).is_nan() {
        bits | QUIET_F32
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
/// component is read: the imaginary one, whatever it is, never changes the answer. A finite F64
/// magnitude from 2^128 up has no `u128` integer part: Exact and Truncate refuse it and
/// Saturate clamps it.
pub(super) fn to_integer(lane: Lane, mode: CastMode, limits: Limits) -> Option<Int> {
    let number = value(lane.re);
    let negative = number.is_sign_negative();
    let ceiling = |negative: bool| {
        if negative { limits.below } else { limits.above }
    };
    let beyond_u128 = number.abs() >= TWO_POW_128;

    if mode == CastMode::Saturate {
        let magnitude = if number.is_nan() {
            return Some(Int::of(false, 0));
        } else if beyond_u128 {
            u128::MAX
        } else {
            number.abs().trunc() as u128
        };
        return Some(Int::of(negative, magnitude.min(ceiling(negative))));
    }

    if !number.is_finite() || beyond_u128 || (mode == CastMode::Exact && number.fract() != 0.0) {
        return None;
    }

    let magnitude = number.abs().trunc() as u128;
    let result = Int::of(negative, magnitude);
    let limit = ceiling(matches!(result, Int::Negative(_)));

    (magnitude <= limit).then_some(result)
}
