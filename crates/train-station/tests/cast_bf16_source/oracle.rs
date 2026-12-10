//! Independent expectations of a cast from a BF16 source. Each is written from the bfloat16
//! field layout (through the shared `half` decoder), exact value arithmetic and the documented
//! `CastMode` rules, never by calling `cast`.
use train_station::CastMode;

use super::Limits;
use super::half::{BFLOAT16, BINARY16};

/// An integer result as a sign and a magnitude, so a 128-bit lane above `i128::MAX` (a BF16
/// value reaches 3.39e38, above `i128::MAX` and below `u128::MAX`) is exact. Zero is never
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

/// The exact value of a bfloat16 pattern; every bfloat16 value is exact in F32 and F64.
pub(super) fn value(bits: u16) -> f64 {
    f64::from(BFLOAT16.decode(bits))
}

/// The pattern of a value bfloat16 holds exactly.
pub(super) fn exact(value: f64) -> u16 {
    BFLOAT16.encode_exact(value)
}

/// The F32 value a pattern converts to, as a value (a NaN stays a NaN).
pub(super) fn to_f32(bits: u16) -> f32 {
    BFLOAT16.decode(bits)
}

/// The binary16 value of a pattern: rounded to nearest, ties to even, once, from the exact
/// value (never through an F32 step), overflowing to infinity at 65520.
pub(super) fn to_binary16(bits: u16) -> f32 {
    BINARY16.round_f64(value(bits)) as f32
}

/// The value a binary16 pattern holds.
pub(super) fn binary16_value(bits: u16) -> f32 {
    BINARY16.decode(bits)
}

/// Bit equality, except that any NaN equals any NaN (a payload is not part of the contract).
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

/// The Bool of a pattern, or `None` when the mode rejects it (Exact accepts only 0 and 1).
pub(super) fn to_bool(bits: u16, mode: CastMode) -> Option<bool> {
    let magnitude = value(bits);
    match mode {
        CastMode::Exact if magnitude == 0.0 => Some(false),
        CastMode::Exact if magnitude == 1.0 => Some(true),
        CastMode::Exact => None,
        // NaN is not equal to zero, so it is true.
        CastMode::Truncate | CastMode::Saturate => Some(magnitude != 0.0),
    }
}

/// The integer of a pattern within `limits`, or `None` when the mode rejects it. Every finite
/// bfloat16 magnitude is below 2^128, so its integer part is exact in `u128`.
pub(super) fn to_integer(bits: u16, mode: CastMode, limits: Limits) -> Option<Int> {
    let number = value(bits);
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
