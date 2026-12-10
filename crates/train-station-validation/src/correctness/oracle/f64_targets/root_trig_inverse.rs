//! Targets of the root, trigonometric, inverse and hyperbolic families, from the host libm.

use super::{Target, WideOperand, non_finite};
use crate::correctness::oracle::ddouble::DoubleDouble;

/// Rounding allowance of the F64 root and trigonometric family in units of `u = 2^-53`: the host
/// libm reference (below one ulp) plus the candidate's own error (measured within five ulp of it
/// for `tan`, three for `sin` and `cos`).
pub(crate) const ROOT_TRIG_DEPTH: u64 = 16;

/// The host value of `sqrt_f64`, `rsqrt_f64`, `reciprocal_f64`, `sin_f64`, `cos_f64` or `tan_f64`
/// at `x`: `rsqrt` and `reciprocal` are the quotients `1 / sqrt(x)` and `1 / x`, the trigonometric
/// functions the host libm. Large trig arguments share the candidate's host-repair path;
/// the independent sampled accuracy gate is in `f64_sweep`.
pub(crate) fn root_trig_value(family: &str, x: f64) -> Option<f64> {
    match family {
        "sqrt_f64" => Some(x.sqrt()),
        "rsqrt_f64" => Some(1.0 / x.sqrt()),
        "reciprocal_f64" => Some(1.0 / x),
        "sin_f64" => Some(x.sin()),
        "cos_f64" => Some(x.cos()),
        "tan_f64" => Some(x.tan()),
        _ => None,
    }
}

/// Targets of the root and trigonometric family: a non-finite class (a pole, an infinite argument,
/// a negative root) is exact, an exact zero is its bit pattern (the sign of `sin(-0)` and
/// `sqrt(-0)`), and every other value is bounded by `ROOT_TRIG_DEPTH` roundings of its magnitude
/// (never less than the smallest normal).
pub(crate) fn root_trig_targets(family: &str, operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .filter_map(|&x| root_trig_value(family, x))
        .map(|y| match non_finite(y) {
            Some(class) => Target::Class(class),
            None if y == 0.0 => Target::Bits(y.to_bits()),
            None => Target::Bounded {
                exact: DoubleDouble::from_f64(y),
                abs_sum: y.abs().max(f64::MIN_POSITIVE),
                depth: ROOT_TRIG_DEPTH,
                f32_depth: 0,
            },
        })
        .collect()
}

/// `acosh` with `ln_1p` below two (the standard library's `ln` of `x + sqrt(x^2 - 1)` cancels near
/// one); an argument below one is outside the domain.
fn acosh_host(x: f64) -> f64 {
    if x < 1.0 {
        f64::NAN
    } else if x < 2.0 {
        let below = x - 1.0;
        (below + (2.0 * below + below * below).sqrt()).ln_1p()
    } else {
        x.acosh()
    }
}

/// `atanh` through `ln_1p` of the magnitude (the standard library's form cancels for negative
/// arguments near `-1`).
fn atanh_host(x: f64) -> f64 {
    (0.5 * ((2.0 * x.abs()) / (1.0 - x.abs())).ln_1p()).copysign(x)
}

/// Legacy host-libm compatibility estimates of the inverse/hyperbolic family at `x`,
/// with the cancellation-free `acosh` and `atanh` forms above. Independent sampled
/// inverse-trig accuracy bounds are established separately in `f64_sweep`.
pub(crate) fn inverse_hyper_value(family: &str, x: f64) -> Option<f64> {
    match family {
        "asin_f64" => Some(x.asin()),
        "acos_f64" => Some(x.acos()),
        "atan_f64" => Some(x.atan()),
        "sinh_f64" => Some(x.sinh()),
        "cosh_f64" => Some(x.cosh()),
        "tanh_f64" => Some(x.tanh()),
        "asinh_f64" => Some(x.asinh()),
        "acosh_f64" => Some(acosh_host(x)),
        "atanh_f64" => Some(atanh_host(x)),
        _ => None,
    }
}

/// Targets of the inverse and hyperbolic family, scored like `root_trig_targets`: a non-finite
/// class is exact, an exact zero is its bit pattern, every other value is bounded by
/// `ROOT_TRIG_DEPTH` roundings of its magnitude.
pub(crate) fn inverse_hyper_targets(family: &str, operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .filter_map(|&x| inverse_hyper_value(family, x))
        .map(|y| match non_finite(y) {
            Some(class) => Target::Class(class),
            None if y == 0.0 => Target::Bits(y.to_bits()),
            None => Target::Bounded {
                exact: DoubleDouble::from_f64(y),
                abs_sum: y.abs().max(f64::MIN_POSITIVE),
                depth: ROOT_TRIG_DEPTH,
                f32_depth: 0,
            },
        })
        .collect()
}
