//! Declared `lerp` rounding. No FMA.
//!
//! `|weight| < 0.5` (complex: real² + imag² < 0.25, so the square root in `abs` is not taken)
//! evaluates `start + weight * (end - start)`. Every other weight, including a NaN, evaluates
//! `end - (end - start) * (1 - weight)`. Half storage widens to f32 before this formula and
//! narrows once on store.

use crate::dtype::{C64, C128};

/// Real formula in f32. Each subtraction, multiplication and addition rounds once.
#[inline(always)]
pub(super) fn lerp_f32(start: f32, end: f32, weight: f32) -> f32 {
    let delta = end - start;
    if weight.abs() < 0.5 {
        start + weight * delta
    } else {
        end - delta * (1.0 - weight)
    }
}

/// Real formula in f64.
#[inline(always)]
pub(super) fn lerp_f64(start: f64, end: f64, weight: f64) -> f64 {
    let delta = end - start;
    if weight.abs() < 0.5 {
        start + weight * delta
    } else {
        end - delta * (1.0 - weight)
    }
}

/// Complex64 formula. The complement is `1 - weight`, component-wise.
#[inline(always)]
pub(super) fn lerp_c64(start: C64, end: C64, weight: C64) -> C64 {
    let delta = end - start;
    if weight.re * weight.re + weight.im * weight.im < 0.25 {
        start + weight * delta
    } else {
        let complement = C64::new(1.0 - weight.re, 0.0 - weight.im);
        end - delta * complement
    }
}

/// Complex128 formula.
#[inline(always)]
pub(super) fn lerp_c128(start: C128, end: C128, weight: C128) -> C128 {
    let delta = end - start;
    if weight.re * weight.re + weight.im * weight.im < 0.25 {
        start + weight * delta
    } else {
        let complement = C128::new(1.0 - weight.re, 0.0 - weight.im);
        end - delta * complement
    }
}
