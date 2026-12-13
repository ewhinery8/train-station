//! Expected F64 values and gradients of `gelu` (both approximations), `leaky_relu` and `clamp`,
//! whose attributes (approximation byte, f32 slope, f32 bound pair) travel with the case.
//!
//! `gelu` values come from the host `erfc` (`x Phi(x)` with `Phi = erfc(-x/sqrt2)/2`, never
//! `1 + erf`) and the stable logistic of `eval_act`, which share nothing with the candidate's
//! FreeBSD-derived cores; the slope of each form is formed from the input with the host
//! functions and scored within `ROOT_TRIG_DEPTH` roundings of the terms it combines, widened by
//! the argument-rounding factor `1 + x^2` (erf) or `1 + |u|` (tanh). `leaky_relu` and `clamp`
//! select an input, a product by the f32 slope or a bound, so every finite target is a bit
//! pattern and the seed passes through or is multiplied once.

use super::f64_targets::{ROOT_TRIG_DEPTH, Target, WideOperand, non_finite};
use super::f64_vjp::{SlotTargets, gradient_target};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_act::{
    clamp_pair, clamp_passes, gelu_erf_f64, gelu_erf_grad_f64, gelu_tanh_f64, gelu_tanh_grad_f64,
    sigmoid_f64,
};

/// Families this module scores.
pub(crate) fn is_attribute_family(family: &str) -> bool {
    matches!(family, "gelu_f64" | "leaky_relu_f64" | "clamp_f64")
}

fn tanh_form(attributes: &[u8]) -> bool {
    attributes.first().copied() == Some(1)
}

fn slope_of(attributes: &[u8]) -> f64 {
    match attributes {
        [first, second, third, fourth, ..] => {
            f64::from(f32::from_le_bytes([*first, *second, *third, *fourth]))
        }
        _ => 0.0,
    }
}

/// ATen's scalar `clamp`: a NaN bound fills NaN, a NaN input stays NaN, reversed bounds give `max`.
fn clamp_value(x: f64, (min, max): (f64, f64)) -> f64 {
    if min.is_nan() || max.is_nan() {
        f64::NAN
    } else if x.is_nan() {
        x
    } else if min > max || x > max {
        max
    } else if x < min {
        min
    } else {
        x
    }
}

fn bits_or_class(value: f64) -> Target {
    match non_finite(value) {
        Some(class) => Target::Class(class),
        None => Target::Bits(value.to_bits()),
    }
}

/// Forward targets of one attribute family over a single operand.
pub(crate) fn attribute_targets(
    family: &str,
    operand: &WideOperand,
    attributes: &[u8],
) -> Vec<Target> {
    let tanh = tanh_form(attributes);
    let slope = slope_of(attributes);
    let bounds = clamp_pair(attributes);
    operand
        .values
        .iter()
        .map(|&x| match family {
            "leaky_relu_f64" => bits_or_class(if x.is_nan() || x > 0.0 { x } else { x * slope }),
            "clamp_f64" => bits_or_class(clamp_value(x, bounds)),
            _ => {
                let y = if tanh {
                    gelu_tanh_f64(x)
                } else {
                    gelu_erf_f64(x)
                };
                match non_finite(y) {
                    Some(class) => Target::Class(class),
                    None if y == 0.0 => Target::Bits(y.to_bits()),
                    None => Target::Bounded {
                        exact: DoubleDouble::from_f64(y),
                        abs_sum: (y.abs() * widening(x, tanh)).clamp(f64::MIN_POSITIVE, f64::MAX),
                        depth: ROOT_TRIG_DEPTH,
                        f32_depth: 0,
                    },
                }
            }
        })
        .collect()
}

/// The factor the argument's rounding adds to the relative error of a `gelu` value or term.
fn widening(x: f64, tanh: bool) -> f64 {
    // Capped: past a few hundred the result is `x` or a saturated slope, whose relative error is
    // the plain rounding of the final product.
    let factor = if tanh {
        1.0 + 2.0 * (0.797_884_560_802_865_4 * (x.abs() + 0.044_715 * x.abs().powi(3)))
    } else {
        1.0 + x * x
    };

    factor.min(1.0e4)
}

/// Magnitude of the terms the `gelu` slope combines at `x` (`Phi + |x| phi`, or the logistic and
/// the `sech^2` term of the tanh form), for the rounding scale of the gradient target.
fn slope_scale(x: f64, tanh: bool) -> f64 {
    if tanh {
        let beta = (2.0 / std::f64::consts::PI).sqrt();
        let argument = beta * (x + 0.044_715 * x * x * x);
        let exponentials = argument.exp() + (-argument).exp();
        let sech_squared = 4.0 / (exponentials * exponentials);
        let right = 0.5 * x.abs() * sech_squared * beta * (1.0 + 3.0 * 0.044_715 * x * x);
        sigmoid_f64(2.0 * argument) + if sech_squared == 0.0 { 0.0 } else { right }
    } else {
        let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let cdf = 0.5 * super::eval::libm_erfc(-x * std::f64::consts::FRAC_1_SQRT_2);
        cdf + x.abs() * phi
    }
}

/// Gradient targets of one attribute family for a finite `seed`.
pub(crate) fn attribute_vjp(
    family: &str,
    operand: &WideOperand,
    seed: &[f64],
    attributes: &[u8],
) -> Vec<SlotTargets> {
    let tanh = tanh_form(attributes);
    let slope = slope_of(attributes);
    let bounds = clamp_pair(attributes);

    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| match family {
            "leaky_relu_f64" => bits_or_class(if x > 0.0 {
                seed_value
            } else {
                seed_value * slope
            }),
            "clamp_f64" => bits_or_class(if clamp_passes(x, bounds, attributes) {
                seed_value
            } else {
                0.0
            }),
            _ => {
                let value = if tanh {
                    gelu_tanh_grad_f64(x, seed_value)
                } else {
                    gelu_erf_grad_f64(x, seed_value)
                };
                gradient_target(
                    value,
                    seed_value.abs() * slope_scale(x, tanh) * widening(x, tanh),
                )
            }
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}

#[cfg(test)]
mod tests;
