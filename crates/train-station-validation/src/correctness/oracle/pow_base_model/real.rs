//! Independent real-power reference for the new floating cells; no host pow/log/exp.
//!
//! Logarithms use 64 terms of 2*atanh((m-1)/(m+1)), |ratio| <= 1/3, with a
//! double-double quotient and exponent reconstruction. The tail is below 2^-205.
//! As in the S17.11b logarithm reference, the accumulated relative error is below
//! 2^-72 (near one the subtraction is exact). Multiplication by the exponent is
//! bounded before it can overflow; the exponential argument has magnitude < 800.
//! Thus propagated absolute argument error is below 800*2^-72 < 2^-62.
//! Forty Taylor terms on a remainder of magnitude < 0.36 have tail below 2^-217;
//! fewer than 512 double-double operations add relative error below 2^-79.
//! A relative radius of 2^-60 encloses both errors before destination rounding.
//! Tiny arguments round exactly to one. Scaling subnormals rounds in integer
//! units of 2^-1074, retaining the low word at ties. Endpoints describe uncertainty;
//! callers must check BOTH endpoints, never treat their center as exact truth.
//!
//! This reference supplies mathematical accuracy, not a LibTorch exception certificate.

use std::sync::OnceLock;

use crate::correctness::oracle::ddouble::DoubleDouble;

/// Rounded extreme endpoints for real tensor-tensor power, including C99 classes.
pub(crate) fn real_pow_enclosure(base: f64, exponent: f64) -> [f64; 2] {
    let magnitude = base.abs();
    if exponent == 0.0 || base == 1.0 || (base == -1.0 && exponent.is_infinite()) {
        return [1.0; 2];
    }

    if base.is_nan() || exponent.is_nan() {
        return [f64::NAN; 2];
    }

    let integral = exponent.is_finite() && exponent.trunc() == exponent;
    let odd = integral && exponent.abs() < 9_007_199_254_740_992.0 && exponent as i64 & 1 != 0;
    let negative = base.is_sign_negative() && odd;

    if magnitude == 0.0 || magnitude.is_infinite() {
        let infinite = (magnitude == 0.0) == (exponent < 0.0);
        let result = if infinite { f64::INFINITY } else { 0.0 };
        return [if negative { -result } else { result }; 2];
    }

    if exponent.is_infinite() {
        return [if (magnitude > 1.0) == (exponent > 0.0) {
            f64::INFINITY
        } else {
            0.0
        }; 2];
    }

    if base < 0.0 && !integral {
        return [f64::NAN; 2];
    }

    if magnitude == 1.0 {
        return [if negative { -1.0 } else { 1.0 }; 2];
    }

    let logarithm = real_log(magnitude);
    let grows = (magnitude > 1.0) == (exponent > 0.0);
    let endpoints = if exponent.abs() > 800.0 / logarithm.hi().abs() {
        [if grows { f64::INFINITY } else { 0.0 }; 2]
    } else {
        exponential(logarithm.mul(DoubleDouble::from_f64(exponent)))
    };

    if negative {
        [-endpoints[1], -endpoints[0]]
    } else {
        endpoints
    }
}

fn logarithm_two() -> DoubleDouble {
    static VALUE: OnceLock<DoubleDouble> = OnceLock::new();
    *VALUE.get_or_init(|| logarithm_series(DoubleDouble::from_f64(1.0).div_f64(3.0)))
}

fn quotient(numerator: DoubleDouble, denominator: DoubleDouble) -> DoubleDouble {
    let first = numerator.hi() / denominator.hi();
    let remainder = numerator.sub(denominator.mul(DoubleDouble::from_f64(first)));
    let second = remainder.hi() / denominator.hi();
    let remainder = remainder.sub(denominator.mul(DoubleDouble::from_f64(second)));
    DoubleDouble::two_sum(first, second).add_f64(remainder.hi() / denominator.hi())
}

fn logarithm_series(ratio: DoubleDouble) -> DoubleDouble {
    let square = ratio.mul(ratio);
    let mut power = ratio;
    let mut sum = DoubleDouble::zero();

    for index in 0..64 {
        sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
        power = power.mul(square);
    }

    sum.scale(2.0)
}

/// Independent natural logarithm for positive finite real-power operands.
pub(crate) fn real_log(mut input: f64) -> DoubleDouble {
    let mut exponent = 0;

    if !(0.5..=2.0).contains(&input) {
        if input < f64::MIN_POSITIVE {
            input *= 2.0f64.powi(52);
            exponent = -52;
        }
        let shift = ((input.to_bits() >> 52) as i32) - 1023;
        input *= 2.0f64.powi(-shift);
        exponent += shift;
    }

    let ratio = quotient(
        DoubleDouble::two_sum(input, -1.0),
        DoubleDouble::two_sum(input, 1.0),
    );

    logarithm_series(ratio).add(logarithm_two().mul(DoubleDouble::from_f64(f64::from(exponent))))
}

fn exponential(argument: DoubleDouble) -> [f64; 2] {
    if argument.hi() > 710.0 {
        return [f64::INFINITY; 2];
    }

    if argument.hi() < -746.0 {
        return [0.0; 2];
    }

    if argument.hi().abs() < 2.0f64.powi(-54) {
        return [1.0; 2];
    }

    let logarithm = logarithm_two();
    let exponent = (argument.hi() / logarithm.hi()).round() as i32;
    let reduced = argument.sub(logarithm.mul(DoubleDouble::from_f64(f64::from(exponent))));
    let mut term = DoubleDouble::from_f64(1.0);
    let mut value = term;

    for divisor in 1..=40 {
        term = term.mul(reduced).div_f64(f64::from(divisor));
        value = value.add(term);
    }

    let radius = value.hi().abs() * 2.0f64.powi(-60);
    [
        round_scaled(value.add_f64(-radius), exponent),
        round_scaled(value.add_f64(radius), exponent),
    ]
}

fn round_scaled(value: DoubleDouble, exponent: i32) -> f64 {
    if exponent < -1021 {
        let units = value.scale(2.0f64.powi(exponent + 1074));
        let integer = units.hi().floor();
        let offset = units.add_f64(-integer).add_f64(-0.5);
        let above = offset.hi() > 0.0 || (offset.hi() == 0.0 && offset.lo() > 0.0);
        let tie = offset.hi() == 0.0 && offset.lo() == 0.0;
        let rounded = integer + f64::from(u8::from(above || (tie && integer as u64 & 1 == 1)));
        return rounded * f64::from_bits(1);
    }

    let first = exponent / 2;
    value.value() * 2.0f64.powi(first) * 2.0f64.powi(exponent - first)
}

#[cfg(test)]
mod tests;
