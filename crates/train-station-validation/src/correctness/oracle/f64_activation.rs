//! Expected F64 values and gradients of `erf`, `erfc`, `sigmoid`, `silu` and `relu`.
//!
//! The values come from the host libm (`erf`, `erfc`) and the lower-tail-safe logistic forms of
//! `eval_act`, which share nothing with the candidate's FreeBSD-derived cores and the single
//! `exp(-|x|)` of its activation cores. The gradients are formed from the input with the host
//! functions: the exact slope (`erf`, `erfc`: `exp(-x^2)` from the exact split of `x^2`), the
//! slope of the logistic as `e / (1 + e)^2`, and `silu` as the form LibTorch uses with the
//! tolerance scaled by the terms it combines (its slope cancels near `x = -1.28`).

use super::f64_targets::{ROOT_TRIG_DEPTH, Target, WideOperand, non_finite};
use super::f64_vjp::{SlotTargets, gradient_target};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval::{libm_erf, libm_erfc};
use crate::correctness::oracle::eval_act::{relu_f64, sigmoid_f64, silu_f64};

/// The host value of an activation family member at `x`.
pub(crate) fn activation_value(family: &str, x: f64) -> Option<f64> {
    match family {
        "erf_f64" => Some(libm_erf(x)),
        "erfc_f64" => Some(libm_erfc(x)),
        "sigmoid_f64" => Some(sigmoid_f64(x)),
        "silu_f64" => Some(silu_f64(x)),
        "relu_f64" => Some(relu_f64(x)),
        _ => None,
    }
}

/// Targets of the family: a non-finite class is exact, `relu` and an exact zero are their bit
/// patterns, every other value is bounded by `ROOT_TRIG_DEPTH` roundings of its magnitude.
pub(crate) fn activation_targets(family: &str, operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .filter_map(|&x| activation_value(family, x))
        .map(|y| match non_finite(y) {
            Some(class) => Target::Class(class),
            None if y == 0.0 || family == "relu_f64" => Target::Bits(y.to_bits()),
            None => Target::Bounded {
                exact: DoubleDouble::from_f64(y),
                abs_sum: y.abs().max(f64::MIN_POSITIVE),
                depth: ROOT_TRIG_DEPTH,
                f32_depth: 0,
            },
        })
        .collect()
}

/// `exp(-x^2)` from the exact split `x^2 = hi + lo` (the rounded `x * x` shifts the exponent by
/// `x^2 u`, tens of ulp at `x = 5`); zero at an infinite argument, NaN at NaN.
fn exp_neg_square(x: f64) -> f64 {
    if x.is_infinite() {
        return 0.0;
    }

    let hi = x * x;
    let lo = x.mul_add(x, -hi);

    (-hi).exp() * (1.0 - lo)
}

/// The host slope and the magnitude of the terms it combines at `x`, for the families whose
/// gradient is `seed * slope`.
fn slope_and_scale(family: &str, x: f64) -> (f64, f64) {
    match family {
        "erf_f64" => {
            let slope = std::f64::consts::FRAC_2_SQRT_PI * exp_neg_square(x);
            (slope, slope)
        }
        "erfc_f64" => {
            let slope = -std::f64::consts::FRAC_2_SQRT_PI * exp_neg_square(x);
            (slope, -slope)
        }
        "sigmoid_f64" => {
            let decay = (-x.abs()).exp();
            let slope = decay / ((1.0 + decay) * (1.0 + decay));
            (slope, slope)
        }
        "silu_f64" => {
            // `sigmoid (1 + x (1 - sigmoid))`: the complement is the other quotient of the logistic.
            let sigmoid = sigmoid_f64(x);
            let complement = sigmoid_f64(-x);
            (
                sigmoid * (1.0 + x * complement),
                sigmoid * (1.0 + x.abs() * complement),
            )
        }
        _ => (f64::NAN, f64::NAN),
    }
}

/// Gradient targets: `relu` passes the seed where `x > 0` (and at NaN, as `threshold_backward`)
/// and is `+0` elsewhere, bit for bit; the others are `seed * slope` within `ROOT_TRIG_DEPTH + 8`
/// roundings of the magnitude of the terms, with the class of an infinite or NaN argument.
pub(crate) fn activation_vjp(
    family: &str,
    operand: &WideOperand,
    seed: &[f64],
) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            if family == "relu_f64" {
                let value = if x <= 0.0 { 0.0 } else { seed_value };
                return match non_finite(value) {
                    Some(class) => Target::Class(class),
                    None => Target::Bits(value.to_bits()),
                };
            }
            let (slope, scale) = slope_and_scale(family, x);
            gradient_target(seed_value * slope, seed_value.abs() * scale)
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}

#[cfg(test)]
mod tests;
