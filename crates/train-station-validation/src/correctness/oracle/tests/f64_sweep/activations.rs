//! Independent activation references. No host erf/exp or candidate coefficients are used.
//!
//! Below one, erf uses its alternating integrated exponential series (64 terms,
//! remainder <2^-290). Above one, the Laplace continued fraction for erfc has
//! positive coefficients n/2; consecutive finite convergents bracket its value.
//! We retain both convergents rather than assume convergence from agreement.
//! Pi comes from Machin's formula with 100 arctangent terms (tail <2^-460).
//! Exponentials use a 48-term Taylor series after an independently summed ln2.
//!
//! Double-double operations contribute at most 128u² each for u=2^-53.
//! Fewer than 8192 operations, including recurrence propagation and range
//! reduction by |k|<2048, leave relative error below 2^-74; use 2^-68 for
//! endpoint construction. Erf's alternating sum below one has condition <8.
//! Tiny products are scaled into the normal range before their final rounding.
//! The logistic retains its scaled exponential through the SiLU product, so
//! a representable result is not erased by an underflowed intermediate.

use std::sync::OnceLock;

use super::super::super::ddouble::DoubleDouble;

const RADIUS: f64 = 3.388_131_789_017_201_4e-21; // 2^-68.
pub(super) const LEAKY_SLOPE: f64 = 0.1;

pub(super) fn divide(numerator: DoubleDouble, denominator: DoubleDouble) -> DoubleDouble {
    let first = numerator.hi() / denominator.hi();
    let residual = numerator.sub(denominator.mul(DoubleDouble::from_f64(first)));
    let second = residual.hi() / denominator.hi();
    let residual = residual.sub(denominator.mul(DoubleDouble::from_f64(second)));

    DoubleDouble::two_sum(first, second).add_f64(residual.hi() / denominator.hi())
}

fn arctangent_reciprocal(divisor: f64) -> DoubleDouble {
    let ratio = DoubleDouble::from_f64(1.0).div_f64(divisor);
    let negative_square = ratio.mul(ratio).neg();
    let mut power = ratio;
    let mut sum = DoubleDouble::zero();

    for index in 0..100 {
        sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
        power = power.mul(negative_square);
    }

    sum
}

pub(super) fn inverse_root_pi() -> DoubleDouble {
    static VALUE: OnceLock<DoubleDouble> = OnceLock::new();

    *VALUE.get_or_init(|| {
        let pi = arctangent_reciprocal(5.0)
            .scale(16.0)
            .sub(arctangent_reciprocal(239.0).scale(4.0));
        let mut root = DoubleDouble::from_f64(pi.hi().sqrt());

        for _ in 0..2 {
            root = root.add(divide(pi.sub(root.mul(root)), root.scale(2.0)));
        }

        divide(DoubleDouble::from_f64(1.0), root)
    })
}

fn logarithm_two() -> DoubleDouble {
    static VALUE: OnceLock<DoubleDouble> = OnceLock::new();

    *VALUE.get_or_init(|| {
        let third = DoubleDouble::from_f64(1.0).div_f64(3.0);
        let ninth = third.mul(third);
        let mut power = third;
        let mut sum = DoubleDouble::zero();

        for index in 0..80 {
            sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
            power = power.mul(ninth);
        }

        sum.scale(2.0)
    })
}

pub(super) fn exponential(input: DoubleDouble) -> (DoubleDouble, i32) {
    let logarithm = logarithm_two();
    let exponent = (input.hi() / logarithm.hi()).round() as i32;
    let reduced = input.sub(logarithm.mul(DoubleDouble::from_f64(f64::from(exponent))));
    let mut term = DoubleDouble::from_f64(1.0);
    let mut sum = term;

    for divisor in 1..=48 {
        term = term.mul(reduced).div_f64(f64::from(divisor));
        sum = sum.add(term);
    }

    (sum, exponent)
}

fn round_scaled(mut value: DoubleDouble, mut exponent: i32) -> f64 {
    let negative = value.hi().is_sign_negative();

    if negative {
        value = value.neg();
    }

    if value.hi() != 0.0 {
        let normalization = ((value.hi().to_bits() >> 52) & 0x7ff) as i32 - 1023;
        value = value.scale(2.0f64.powi(-normalization));
        exponent += normalization;
    }
    if exponent < -1075 {
        return if negative { -0.0 } else { 0.0 };
    }

    let rounded = if exponent < -1021 {
        let units = value.scale(2.0f64.powi(exponent + 1074));
        let integer = units.hi().floor();
        let fraction = units.add_f64(-integer).add_f64(-0.5);
        let above = fraction.hi() > 0.0 || (fraction.hi() == 0.0 && fraction.lo() > 0.0);
        let tie = fraction.hi() == 0.0 && fraction.lo() == 0.0;

        (integer + f64::from(u8::from(above || (tie && integer as u64 & 1 == 1))))
            * f64::from_bits(1)
    } else {
        let first = exponent / 2;

        value.value() * 2.0f64.powi(first) * 2.0f64.powi(exponent - first)
    };

    if negative { -rounded } else { rounded }
}

pub(super) fn endpoints(value: DoubleDouble, exponent: i32) -> [f64; 2] {
    let radius = value.hi().abs() * RADIUS;

    [
        round_scaled(value.add_f64(-radius), exponent),
        round_scaled(value.add_f64(radius), exponent),
    ]
}

pub(super) fn erf_series(input: DoubleDouble) -> DoubleDouble {
    let negative_square = input.mul(input).neg();
    let mut term = DoubleDouble::from_f64(1.0);
    let mut sum = term;

    for index in 1..64 {
        term = term.mul(negative_square).div_f64(f64::from(index));
        sum = sum.add(term.div_f64(f64::from(2 * index + 1)));
    }

    sum.mul(inverse_root_pi()).mul(input.scale(2.0))
}

pub(super) fn erfc_fraction(input: DoubleDouble, depth: i32) -> DoubleDouble {
    let mut denominator = input;

    for index in (1..=depth).rev() {
        denominator =
            divide(DoubleDouble::from_f64(f64::from(index) * 0.5), denominator).add(input);
    }

    divide(inverse_root_pi(), denominator)
}

fn error_function(family: &str, input: f64) -> [f64; 2] {
    let magnitude = input.abs();
    let complement = family == "erfc_f64";

    if magnitude == 0.0 {
        return [if complement { 1.0 } else { input }; 2];
    }
    if magnitude >= if complement { 28.0 } else { 6.0 } {
        return [if complement {
            if input.is_sign_negative() { 2.0 } else { 0.0 }
        } else {
            1.0f64.copysign(input)
        }; 2];
    }
    if magnitude < 2.0f64.powi(-500) {
        if complement {
            return [1.0; 2];
        }

        return endpoints(
            inverse_root_pi().mul(DoubleDouble::from_f64(input * 2.0f64.powi(513))),
            -512,
        );
    }

    if magnitude <= 1.0 {
        let erf = erf_series(DoubleDouble::from_f64(magnitude));
        let value = if complement {
            if input.is_sign_negative() {
                DoubleDouble::from_f64(1.0).add(erf)
            } else {
                DoubleDouble::from_f64(1.0).sub(erf)
            }
        } else if input.is_sign_negative() {
            erf.neg()
        } else {
            erf
        };

        return endpoints(value, 0);
    }

    let (decay, exponent) = exponential(DoubleDouble::two_prod(magnitude, magnitude).neg());
    let first = decay.mul(erfc_fraction(DoubleDouble::from_f64(magnitude), 512));
    let second = decay.mul(erfc_fraction(DoubleDouble::from_f64(magnitude), 513));
    let (first, second, exponent) = if complement && !input.is_sign_negative() {
        (first, second, exponent)
    } else {
        // Any complement erased here is below 2^-1074 and cannot alter a
        // result near one or two. Larger tails remain in double-double.
        let scale = if exponent < -1074 {
            0.0
        } else {
            2.0f64.powi(exponent)
        };
        let constant = if complement { 2.0 } else { 1.0 };
        let first = DoubleDouble::from_f64(constant).sub(first.scale(scale));
        let second = DoubleDouble::from_f64(constant).sub(second.scale(scale));

        if !complement && input.is_sign_negative() {
            (first.neg(), second.neg(), 0)
        } else {
            (first, second, 0)
        }
    };

    let first = endpoints(first, exponent);
    let second = endpoints(second, exponent);

    [first[0].min(second[0]), first[1].max(second[1])]
}

pub(super) fn enclosure(family: &str, input: f64) -> [f64; 2] {
    if input.is_nan() {
        return [f64::NAN; 2];
    }
    if matches!(family, "erf_f64" | "erfc_f64") {
        return error_function(family, input);
    }
    if family == "relu_f64" {
        return [if input < 0.0 { 0.0 } else { input }; 2];
    }
    if family == "leaky_relu_f64" {
        return [if input > 0.0 {
            input
        } else {
            input * LEAKY_SLOPE
        }; 2];
    }
    if input.is_infinite() {
        return [match (family, input.is_sign_negative()) {
            ("sigmoid_f64", true) => 0.0,
            ("sigmoid_f64", false) => 1.0,
            (_, true) => f64::NAN,
            _ => input,
        }; 2];
    }
    if input == 0.0 {
        return [if family == "sigmoid_f64" { 0.5 } else { input }; 2];
    }
    if family == "silu_f64" && input.abs() < 2.0f64.powi(-500) {
        // The omitted relative correction |x|/2 is far inside RADIUS.
        return endpoints(
            DoubleDouble::from_f64(input * 2.0f64.powi(512)).scale(0.5),
            -512,
        );
    }
    if input.abs() > 40.0 && input > 0.0 {
        return [if family == "sigmoid_f64" { 1.0 } else { input }; 2];
    }
    if input < -754.0 {
        return [if family == "sigmoid_f64" { 0.0 } else { -0.0 }; 2];
    }

    let (decay, exponent) = exponential(DoubleDouble::from_f64(-input.abs()));
    let (value, exponent) = if input.abs() > 40.0 {
        (decay, exponent)
    } else {
        let decay = decay.scale(2.0f64.powi(exponent));
        let numerator = if input < 0.0 {
            decay
        } else {
            DoubleDouble::from_f64(1.0)
        };

        (divide(numerator, decay.add_f64(1.0)), 0)
    };

    let value = if family == "silu_f64" {
        value.mul(DoubleDouble::from_f64(input))
    } else {
        value
    };

    endpoints(value, exponent)
}

pub(super) fn boundary_values() -> Vec<f64> {
    let mut values = super::boundary_values();

    for anchor in [
        0.25f64,
        0.84375,
        1.0,
        1.25,
        1.0 / 0.35,
        6.0,
        26.0,
        27.0,
        28.0,
        36.0,
        40.0,
        708.0,
        744.0,
        745.0,
        746.0,
        750.0,
        754.0,
    ] {
        for bits in (anchor.to_bits() - 4)..=(anchor.to_bits() + 4) {
            values.extend([f64::from_bits(bits), -f64::from_bits(bits)]);
        }
    }
    for index in 0..=2048 {
        let value = f64::from(index) / 64.0;

        values.extend([value, -value]);
    }

    values
}

/// The logistic correction to `(1+x) exp(x)` is smaller than 2^-1000
/// relative for x<-708, inside the independent exponential's 2^-68 enclosure.
/// Keep the normal mantissa until the seeded product is rounded to subnormal.
pub(super) fn silu_tail_gradient_enclosure(input: f64, seed: f64) -> [f64; 2] {
    let (decay, exponent) = exponential(DoubleDouble::from_f64(input));
    let value = decay
        .mul(DoubleDouble::two_sum(1.0, input))
        .mul(DoubleDouble::from_f64(seed));

    endpoints(value, exponent)
}

/// The same 24-rounding, term-scaled allowance as the existing activation VJP
/// oracle, now around independent double-double series rather than host libm.
pub(super) fn gradient_target(
    family: &str,
    input: f64,
    seed: f64,
) -> super::super::super::f64_targets::Target {
    use super::super::super::f64_targets::{ROOT_TRIG_DEPTH, Target};

    if family == "relu_f64" {
        return Target::Bits(if input <= 0.0 { 0.0f64 } else { seed }.to_bits());
    }
    if family == "leaky_relu_f64" {
        return Target::Bits(
            if input > 0.0 {
                seed
            } else {
                seed * LEAKY_SLOPE
            }
            .to_bits(),
        );
    }

    let (slope, scale) = if matches!(family, "erf_f64" | "erfc_f64") {
        let (decay, exponent) = exponential(DoubleDouble::two_prod(input, input).neg());
        let slope = decay
            .scale(2.0f64.powi(exponent))
            .mul(inverse_root_pi())
            .scale(2.0);
        let magnitude = slope.hi().abs();

        (
            if family == "erfc_f64" {
                slope.neg()
            } else {
                slope
            },
            magnitude,
        )
    } else {
        let (decay, exponent) = exponential(DoubleDouble::from_f64(-input.abs()));
        let decay = decay.scale(2.0f64.powi(exponent));
        let denominator = decay.add_f64(1.0);
        let near_zero = divide(decay, denominator);
        let near_one = divide(DoubleDouble::from_f64(1.0), denominator);

        if family == "sigmoid_f64" {
            let slope = near_zero.mul(near_one);

            (slope, slope.hi().abs())
        } else {
            let (sigmoid, complement) = if input < 0.0 {
                (near_zero, near_one)
            } else {
                (near_one, near_zero)
            };
            let term = complement.mul(DoubleDouble::from_f64(input));
            let slope = sigmoid.mul(term.add_f64(1.0));

            (slope, sigmoid.hi().abs() * (1.0 + term.hi().abs()))
        }
    };

    Target::Bounded {
        exact: slope.mul(DoubleDouble::from_f64(seed)),
        abs_sum: (scale * seed.abs()).max(f64::MIN_POSITIVE),
        depth: ROOT_TRIG_DEPTH + 8,
        f32_depth: 0,
    }
}
