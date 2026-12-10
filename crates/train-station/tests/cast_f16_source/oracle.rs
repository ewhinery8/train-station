//! Independent expectations of a cast from an F16 source. Each is written from the binary16
//! field layout (through the shared `half` decoder), exact value arithmetic and the documented
//! `CastMode` rules, never by calling `cast`.
use std::ops::RangeInclusive;

use train_station::CastMode;

use super::half::{BFLOAT16, BINARY16};

/// The exact value of a binary16 pattern; every binary16 value is exact in F32 and F64.
pub(super) fn value(bits: u16) -> f64 {
    f64::from(BINARY16.decode(bits))
}

/// The pattern of a value binary16 holds exactly.
pub(super) fn exact(value: f64) -> u16 {
    BINARY16.encode_exact(value)
}

/// The F32 value a pattern converts to, as a value (a NaN stays a NaN).
pub(super) fn to_f32(bits: u16) -> f32 {
    BINARY16.decode(bits)
}

/// The bfloat16 value of a pattern: rounded to nearest, ties to even, once, from the exact value.
pub(super) fn to_bfloat16(bits: u16) -> f32 {
    BFLOAT16.round(BINARY16.decode(bits))
}

/// The value a bfloat16 pattern holds.
pub(super) fn bfloat16_value(bits: u16) -> f32 {
    BFLOAT16.decode(bits)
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

/// The integer of a pattern in `lowest..=highest`, or `None` when the mode rejects it. Every
/// binary16 magnitude is below 2^16, so the truncated value is exact in `i128`.
pub(super) fn to_integer(bits: u16, mode: CastMode, range: RangeInclusive<i128>) -> Option<i128> {
    let (lowest, highest) = (*range.start(), *range.end());
    let magnitude = value(bits);

    if mode == CastMode::Saturate {
        return Some(if magnitude.is_nan() {
            0
        } else if magnitude.is_infinite() {
            if magnitude > 0.0 { highest } else { lowest }
        } else {
            (magnitude.trunc() as i128).clamp(lowest, highest)
        });
    }

    if !magnitude.is_finite() || (mode == CastMode::Exact && magnitude.fract() != 0.0) {
        return None;
    }

    let truncated = magnitude.trunc() as i128;

    range.contains(&truncated).then_some(truncated)
}
