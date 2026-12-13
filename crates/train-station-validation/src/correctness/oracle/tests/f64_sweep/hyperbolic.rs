//! Independent hyperbolic enclosures, using convergent double-double series.
//!
//! Sinh/cosh use their factorial series on [0,1], then exp and its reciprocal.
//! Exp reduces by a series-derived ln(2); 40 Taylor terms on |r|<0.36 leave a
//! tail <2^-217. Beyond 40 the omitted reciprocal has relative size <2^-115.
//! The exponent is kept separately through endpoint construction, including overflow.
//! Tanh uses sinh/cosh near zero and (1-exp(-2x))/(1+exp(-2x)) elsewhere.
//!
//! Asinh uses 96 alternating Taylor terms on [0,1/2] (tail <2^-192 relative).
//! Elsewhere asinh/acosh use a residual-refined root and a logarithm evaluated
//! by 128 terms of 2*atanh((m-1)/(m+1)), |(m-1)/(m+1)|<=1/3. The omitted
//! logarithm tail is <2^-400. Atanh uses that series directly below 1/2 and
//! the difference of two logarithms above it. No host transcendental is used.
//!
//! With u=2^-53, allow 128u^2 per double-double operation and fewer than 2048
//! operations per result. Range-reduction amplification is <2048. The smallest
//! acosh result above zero is >2^-26; forming its log argument can amplify
//! absolute rounding error by at most 2^26. At most eight argument-forming
//! operations incur that amplification (<2^-70 relative); the remaining series
//! and reduction error is <2^-74, including recurrence propagation. Their sum
//! is below 2^-68, our enclosure radius. Large inverse functions omit a correction
//! <2^-82 absolute at x>=2^40, also inside this radius. Tiny odd functions
//! return x only below 2^-28, where their cubic correction is <half an ULP.
//! Underflowed late series terms are negligible for the remaining normal inputs.
//! Both rounded endpoints must satisfy the bound; this is a sampled-domain gate.

use std::sync::OnceLock;

use super::super::super::ddouble::DoubleDouble;

const RELATIVE_RADIUS: f64 = 3.388_131_789_017_201_4e-21; // 2^-68.

pub(super) fn enclosure(family: &str, input: f64) -> [f64; 2] {
    let magnitude = input.abs();

    if input.is_nan()
        || (family == "acosh_f64" && input < 1.0)
        || (family == "atanh_f64" && magnitude > 1.0)
    {
        return [f64::NAN; 2];
    }
    if family == "atanh_f64" && magnitude == 1.0 {
        return [f64::INFINITY.copysign(input); 2];
    }
    if family == "acosh_f64" && input == 1.0 {
        return [0.0; 2];
    }
    if magnitude.is_infinite() {
        return [match family {
            "tanh_f64" => 1.0f64.copysign(input),
            "cosh_f64" | "acosh_f64" => f64::INFINITY,
            _ => input,
        }; 2];
    }
    if family != "acosh_f64" && magnitude < 2.0f64.powi(-28) {
        return [if family == "cosh_f64" { 1.0 } else { input }; 2];
    }
    if matches!(family, "sinh_f64" | "cosh_f64") && magnitude > 711.0 {
        return [if family == "sinh_f64" {
            f64::INFINITY.copysign(input)
        } else {
            f64::INFINITY
        }; 2];
    }
    if family == "tanh_f64" && magnitude > 32.0 {
        return [1.0f64.copysign(input); 2];
    }

    let (value, exponent) = match family {
        "sinh_f64" | "cosh_f64" => hyperbolic(magnitude, family == "cosh_f64"),
        "tanh_f64" => {
            let value = if magnitude <= 1.0 {
                quotient(
                    factorial_series(magnitude, false),
                    factorial_series(magnitude, true),
                )
            } else {
                let decay = exponential(-2.0 * magnitude);
                quotient(DoubleDouble::from_f64(1.0).sub(decay), decay.add_f64(1.0))
            };

            (value, 0)
        }
        "asinh_f64" => (inverse_sine(magnitude), 0),
        "acosh_f64" => (inverse_cosine(input), 0),
        "atanh_f64" => (inverse_tangent(magnitude), 0),
        _ => panic!("no hyperbolic reference for {family}"),
    };

    let value = if input.is_sign_negative() && !matches!(family, "cosh_f64" | "acosh_f64") {
        value.neg()
    } else {
        value
    };

    endpoints(value, exponent)
}

fn endpoints(value: DoubleDouble, exponent: i32) -> [f64; 2] {
    // Preserve the sign when adding a zero low word would erase a negative zero.
    if value.hi() == 0.0 && value.lo() == 0.0 {
        return [value.hi(); 2];
    }

    let radius = value.hi().abs() * RELATIVE_RADIUS;
    let first_scale = 2.0f64.powi(exponent / 2);
    let second_scale = 2.0f64.powi(exponent - exponent / 2);

    [
        value.add_f64(-radius).value() * first_scale * second_scale,
        value.add_f64(radius).value() * first_scale * second_scale,
    ]
}

fn factorial_series(input: f64, cosine: bool) -> DoubleDouble {
    let square = DoubleDouble::two_prod(input, input);
    let mut term = DoubleDouble::from_f64(if cosine { 1.0 } else { input });
    let mut sum = term;

    for index in 1..32 {
        let even = 2 * index;
        let divisor = if cosine {
            even * (even - 1)
        } else {
            even * (even + 1)
        };
        term = term.mul(square).div_f64(f64::from(divisor));
        sum = sum.add(term);
    }

    sum
}

fn hyperbolic(input: f64, cosine: bool) -> (DoubleDouble, i32) {
    if input <= 1.0 {
        return (factorial_series(input, cosine), 0);
    }

    let (value, exponent) = reduced_exponential(input);

    if input > 40.0 {
        return (value.scale(0.5), exponent);
    }

    let value = value.scale(2.0f64.powi(exponent));
    let inverse = quotient(DoubleDouble::from_f64(1.0), value);
    let combined = if cosine {
        value.add(inverse)
    } else {
        value.sub(inverse)
    };

    (combined.scale(0.5), 0)
}

fn reduced_exponential(input: f64) -> (DoubleDouble, i32) {
    let logarithm = logarithm_two();
    let exponent = (input / logarithm.hi()).round() as i32;
    let reduced = DoubleDouble::from_f64(input)
        .sub(logarithm.mul(DoubleDouble::from_f64(f64::from(exponent))));
    let mut term = DoubleDouble::from_f64(1.0);
    let mut sum = term;

    for divisor in 1..=40 {
        term = term.mul(reduced).div_f64(f64::from(divisor));
        sum = sum.add(term);
    }

    (sum, exponent)
}

fn exponential(input: f64) -> DoubleDouble {
    let (value, exponent) = reduced_exponential(input);

    value.scale(2.0f64.powi(exponent))
}

fn inverse_sine(input: f64) -> DoubleDouble {
    if input <= 0.5 {
        let negative_square = DoubleDouble::two_prod(input, input).neg();
        let mut term = DoubleDouble::from_f64(input);
        let mut sum = term;

        for index in 1..96 {
            let odd = 2 * index - 1;
            term = term
                .mul(negative_square)
                .mul(DoubleDouble::from_f64(f64::from(odd * odd)))
                .div_f64(f64::from(2 * index * (2 * index + 1)));
            sum = sum.add(term);
        }

        return sum;
    }

    if input >= 2.0f64.powi(40) {
        return natural_logarithm(DoubleDouble::from_f64(input)).add(logarithm_two());
    }

    let root = square_root(DoubleDouble::two_prod(input, input).add_f64(1.0));

    natural_logarithm(root.add_f64(input))
}

fn inverse_cosine(input: f64) -> DoubleDouble {
    if input >= 2.0f64.powi(40) {
        return natural_logarithm(DoubleDouble::from_f64(input)).add(logarithm_two());
    }

    let radicand = DoubleDouble::two_sum(input, -1.0).mul(DoubleDouble::two_sum(input, 1.0));

    natural_logarithm(square_root(radicand).add_f64(input))
}

fn inverse_tangent(input: f64) -> DoubleDouble {
    if input <= 0.5 {
        return logarithm_series(DoubleDouble::from_f64(input)).scale(0.5);
    }

    natural_logarithm(DoubleDouble::two_sum(1.0, input))
        .sub(natural_logarithm(DoubleDouble::two_sum(1.0, -input)))
        .scale(0.5)
}

fn logarithm_two() -> DoubleDouble {
    static LOGARITHM: OnceLock<DoubleDouble> = OnceLock::new();

    *LOGARITHM.get_or_init(|| logarithm_series(DoubleDouble::from_f64(1.0).div_f64(3.0)))
}

fn logarithm_series(ratio: DoubleDouble) -> DoubleDouble {
    let square = ratio.mul(ratio);
    let mut power = ratio;
    let mut sum = DoubleDouble::zero();

    // Atanh's unreduced ratio can reach 1/2; 128 terms leave <2^-256 relative.
    for index in 0..128 {
        sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
        power = power.mul(square);
    }

    sum.scale(2.0)
}

fn natural_logarithm(mut input: DoubleDouble) -> DoubleDouble {
    let exponent = if (0.5..=2.0).contains(&input.hi()) {
        0
    } else {
        ((input.hi().to_bits() >> 52) as i32) - 1023
    };

    input = input.scale(2.0f64.powi(-exponent));
    let ratio = quotient(input.add_f64(-1.0), input.add_f64(1.0));

    logarithm_series(ratio).add(logarithm_two().mul(DoubleDouble::from_f64(f64::from(exponent))))
}

fn quotient(numerator: DoubleDouble, denominator: DoubleDouble) -> DoubleDouble {
    let first = numerator.hi() / denominator.hi();
    let residual = numerator.sub(denominator.mul(DoubleDouble::from_f64(first)));
    let second = residual.hi() / denominator.hi();
    let residual = residual.sub(denominator.mul(DoubleDouble::from_f64(second)));

    DoubleDouble::two_sum(first, second).add_f64(residual.hi() / denominator.hi())
}

fn square_root(input: DoubleDouble) -> DoubleDouble {
    let mut root = DoubleDouble::from_f64(input.hi().sqrt());

    for _ in 0..2 {
        root = root.add(quotient(input.sub(root.mul(root)), root.scale(2.0)));
    }

    root
}

/// Mathematical derivatives for finite smooth inputs: |x|<=350 for the direct
/// functions, |x|<=1e100 for inverses, acosh x>1, atanh |x|<1. Seeds are normal
/// and bounded by two. Extreme IEEE branches are checked separately from accuracy.
pub(super) fn gradient_enclosure(family: &str, input: f64, seed: f64) -> [f64; 2] {
    let value = match family {
        "sinh_f64" | "cosh_f64" => {
            let (value, exponent) = hyperbolic(input.abs(), family == "sinh_f64");
            let sign = if family == "cosh_f64" && input.is_sign_negative() {
                -1.0
            } else {
                1.0
            };

            value
                .scale(2.0f64.powi(exponent))
                .mul(DoubleDouble::from_f64(sign * seed))
        }
        "tanh_f64" => {
            let decay = exponential(-2.0 * input.abs());
            let denominator = decay.add_f64(1.0);

            quotient(
                decay.scale(4.0).mul(DoubleDouble::from_f64(seed)),
                denominator.mul(denominator),
            )
        }
        _ => {
            let square = DoubleDouble::two_prod(input, input);
            let denominator = match family {
                "asinh_f64" => square_root(square.add_f64(1.0)),
                "acosh_f64" => square_root(square.add_f64(-1.0)),
                "atanh_f64" => DoubleDouble::from_f64(1.0).sub(square),
                _ => panic!("no hyperbolic gradient reference for {family}"),
            };

            quotient(DoubleDouble::from_f64(seed), denominator)
        }
    };

    endpoints(value, 0)
}

pub(super) fn boundary_values() -> Vec<f64> {
    let mut values = super::boundary_values();
    let anchors: [f64; 17] = [
        2.0f64.powi(-32),
        2.0f64.powi(-28),
        2.0f64.powi(-26),
        0.255_412_811_882_995_3,
        0.346_573_590_279_972_65,
        0.5,
        0.549_306_144_334_054_8,
        1.0,
        2.0,
        20.0,
        22.0,
        40.0,
        700.0,
        709.782_712_893_384,
        710.475_860_073_943_9,
        2.0f64.powi(26),
        2.0f64.powi(40),
    ];

    for anchor in anchors {
        for bits in (anchor.to_bits() - 8)..=(anchor.to_bits() + 8) {
            values.push(f64::from_bits(bits));
            values.push(-f64::from_bits(bits));
        }
    }

    for index in 0..=4096 {
        let input = f64::from(index) / 2048.0 - 1.0;
        values.extend([input, input * 32.0, input * 711.0, 1.0 + input.abs()]);
    }

    for exponent in 2..=53 {
        let below_one = 1.0 - 2.0f64.powi(-exponent);

        for input in [below_one.next_down(), below_one, below_one.next_up()] {
            values.push(input);
            values.push(-input);
        }
    }

    values
}
