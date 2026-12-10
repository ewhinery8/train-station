//! Independent GELU enclosures, sharing the activation oracle's DD series and
//! continued-fraction brackets. The argument x/sqrt2 stays double-double, and
//! the Gaussian exponent uses the exact input square, not the rounded argument.
//! Tanh GELU uses a stable logistic with sqrt(2/pi) and 8943/200000 computed in DD.
//!
//! Newton refinement gives sqrt2 a relative error below 2^-100. Combined with
//! Machin pi, the 48-term exponential and positive continued-fraction brackets,
//! fewer than 8192 DD operations contribute <2^-71 relative, including exponent
//! conditioning (<2048) and the CDF subtraction on |x|<=sqrt2 (condition <16).
//! The shared 2^-68 enclosure radius covers these errors. Tiny linear forms
//! omit a relative correction below 2^-499. Large positive forms omit a tail
//! below half an ULP; large negative cutoffs are below half the least subnormal.
//! Every nontrivial enclosure is judged at both rounded endpoints.

use std::sync::OnceLock;

use train_station::GeluApproximation;

use super::super::super::ddouble::DoubleDouble;
use super::super::super::f64_score::gamma_f64;
use super::super::super::f64_targets::ROOT_TRIG_DEPTH;
use super::activations::{
    divide, endpoints, erf_series, erfc_fraction, exponential, inverse_root_pi,
};

fn root_two() -> DoubleDouble {
    static VALUE: OnceLock<DoubleDouble> = OnceLock::new();

    *VALUE.get_or_init(|| {
        let mut root = DoubleDouble::from_f64(core::f64::consts::SQRT_2);

        for _ in 0..2 {
            root = root.add(divide(
                DoubleDouble::from_f64(2.0).sub(root.mul(root)),
                root.scale(2.0),
            ));
        }

        root
    })
}

fn erf_form(input: f64) -> [f64; 2] {
    let magnitude = input.abs();
    let argument = divide(DoubleDouble::from_f64(magnitude), root_two());

    if argument.hi() <= 1.0 {
        let erf = erf_series(argument);
        let cdf = if input < 0.0 {
            DoubleDouble::from_f64(1.0).sub(erf)
        } else {
            DoubleDouble::from_f64(1.0).add(erf)
        };

        return endpoints(cdf.mul(DoubleDouble::from_f64(input)).scale(0.5), 0);
    }

    let (decay, exponent) = exponential(DoubleDouble::two_prod(input, input).scale(-0.5));
    let first = decay.mul(erfc_fraction(argument, 512)).scale(0.5);
    let second = decay.mul(erfc_fraction(argument, 513)).scale(0.5);
    let (first, second, exponent) = if input < 0.0 {
        (
            first.mul(DoubleDouble::from_f64(input)),
            second.mul(DoubleDouble::from_f64(input)),
            exponent,
        )
    } else {
        let scale = 2.0f64.powi(exponent);

        (
            DoubleDouble::from_f64(1.0)
                .sub(first.scale(scale))
                .mul(DoubleDouble::from_f64(input)),
            DoubleDouble::from_f64(1.0)
                .sub(second.scale(scale))
                .mul(DoubleDouble::from_f64(input)),
            0,
        )
    };

    let first = endpoints(first, exponent);
    let second = endpoints(second, exponent);

    [first[0].min(second[0]), first[1].max(second[1])]
}

fn tanh_form(input: f64) -> [f64; 2] {
    let magnitude = input.abs();
    let coefficient = DoubleDouble::from_f64(8943.0).div_f64(200_000.0);
    let beta = root_two().mul(inverse_root_pi());
    let argument = DoubleDouble::two_prod(magnitude, magnitude)
        .mul(coefficient)
        .add_f64(1.0)
        .mul(DoubleDouble::from_f64(magnitude))
        .mul(beta);
    let (decay, exponent) = exponential(argument.scale(-2.0));

    if magnitude > 8.0 {
        // Here exp(-2u)<2^-70; dropping the logistic denominator is
        // inside the enclosure radius, while retaining scaled tail bits.
        return endpoints(decay.mul(DoubleDouble::from_f64(input)), exponent);
    }

    let decay = decay.scale(2.0f64.powi(exponent));
    let numerator = if input < 0.0 {
        decay
    } else {
        DoubleDouble::from_f64(1.0)
    };
    let cdf = divide(numerator, decay.add_f64(1.0));

    endpoints(cdf.mul(DoubleDouble::from_f64(input)), 0)
}

/// Admissible tail VJPs under the existing 24-rounding term-scaled policy,
/// widened by `1+|2u|`: reserve one rounding for the final seed product.
/// In this tail the omitted logistic corrections are <2^-900 relative.
/// Value and error stay normal until the declared F64 Jacobian rounding;
/// its subnormal quantization has no smallest-normal absolute-error floor.
/// A Jacobian rounded to zero keeps the existing `seed * (+0)` branch.
pub(super) fn tanh_tail_gradient_interval(input: f64, seed: f64) -> [f64; 2] {
    let coefficient = DoubleDouble::from_f64(8943.0).div_f64(200_000.0);
    let twice_beta = root_two().mul(inverse_root_pi()).scale(2.0);
    let square = DoubleDouble::two_prod(input, input);
    let argument = square
        .mul(coefficient)
        .add_f64(1.0)
        .mul(DoubleDouble::from_f64(input))
        .mul(twice_beta);
    let derivative = square
        .mul(coefficient)
        .scale(3.0)
        .add_f64(1.0)
        .mul(twice_beta);
    let term = derivative.mul(DoubleDouble::from_f64(input));
    let (decay, exponent) = exponential(argument);
    let value = decay.mul(term.add_f64(1.0));
    let abs_sum = decay.hi().abs() * (1.0 + term.hi().abs()) * (1.0 + argument.hi().abs());
    let allowed = gamma_f64(ROOT_TRIG_DEPTH + 7).unwrap() * abs_sum;
    let first = endpoints(value.add_f64(-allowed), exponent)[0];
    let second = endpoints(value.add_f64(allowed), exponent)[1];
    let seeded = |jacobian| seed * if jacobian == 0.0 { 0.0 } else { jacobian };

    if seed < 0.0 {
        [seeded(second), seeded(first)]
    } else {
        [seeded(first), seeded(second)]
    }
}

pub(super) fn enclosure(approximate: GeluApproximation, input: f64) -> [f64; 2] {
    if input.is_nan() || input == f64::NEG_INFINITY {
        return [f64::NAN; 2];
    }
    if input == f64::INFINITY || input == 0.0 {
        return [input; 2];
    }
    if input.abs() < 2.0f64.powi(-500) {
        return endpoints(
            DoubleDouble::from_f64(input * 2.0f64.powi(512)).scale(0.5),
            -512,
        );
    }

    let tanh = approximate == GeluApproximation::Tanh;

    if input > if tanh { 8.0 } else { 10.0 } {
        return [input; 2];
    }
    if input < if tanh { -24.0 } else { -40.0 } {
        return [-0.0; 2];
    }

    if tanh {
        tanh_form(input)
    } else {
        erf_form(input)
    }
}

pub(super) fn boundary_values() -> Vec<f64> {
    let mut values = super::boundary_values();
    let root = root_two().value();

    for anchor in [
        0.84375 * root,
        1.25 * root,
        (1.0 / 0.35) * root,
        root,
        0.751_791_524_693_564_5,
        0.752_461_422_071_016_4,
        5.0,
        8.0,
        10.0,
        20.0,
        21.0,
        22.0,
        24.0,
        37.0,
        38.0,
        39.0,
        40.0,
    ] {
        for bits in (anchor.to_bits() - 8)..=(anchor.to_bits() + 8) {
            values.extend([f64::from_bits(bits), -f64::from_bits(bits)]);
        }
    }

    for index in 0..=4096 {
        let magnitude = f64::from(index) / 1024.0;

        values.extend([magnitude, -magnitude, -magnitude * 10.0]);
    }

    values
}
