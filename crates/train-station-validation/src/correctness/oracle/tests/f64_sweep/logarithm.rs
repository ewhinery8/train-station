//! Independent logarithm enclosures, using a double-double series rather than lane polynomials.
//!
//! For m in [1/2, 2], ln(m) = 2 sum z^(2k+1)/(2k+1), z=(m-1)/(m+1).
//! With |z| <= 1/3, 64 terms leave a tail below 2^-205. The recurrence uses
//! double-double division and summation, independent of the candidate's rounded ratio,
//! coefficients, Horner evaluation, sqrt(2) split and split logarithm constants.
//! ln(2) uses the same convergent series; ln(10) = ln(1.25) + 3 ln(2).
//!
//! Error accounting with u=2^-53: an error-free sum/product followed by renormalization
//! costs at most 32 u^2 times operand magnitudes; the three quotient corrections cost
//! at most 128 u^2 relatively for a normal quotient. Fewer than 512 such operations,
//! including propagation through |z|<=1/3, give <2^18 u^2 relative series error.
//! Exponent reconstruction uses |e|<=1074. Outside [1/2,2], its result has magnitude
//! at least ln(2), so cancellation amplification is <2048. Inside that interval e=0:
//! near-one cancellation is exact in two-sum. Thus <2^29 u^2 relative error, including
//! base conversion. We use the wider relative radius 2^-72, with five spare bits.
//! Both rounded endpoints are required by the checker; the center is never certified
//! correctly rounded. Exact zeros, powers of two for log2, and tiny log1p are separate.
//!
//! log1p sums 1+x exactly before normalization; for |x|<1/2 it uses z=x/(2+x)
//! directly. For |x|<2^-54, |ln(1+x)-x|<x^2/(2(1-|x|)) is below half an ULP,
//! including subnormals, so returning x is exact and keeps negative zero. Remaining
//! arithmetic has normal significant terms; any underflowed low-word/late-series
//! terms are far below the enclosure radius. No host logarithm is used.

use std::sync::OnceLock;

use super::super::super::ddouble::DoubleDouble;

const RELATIVE_RADIUS: f64 = 2.117_582_368_135_751e-22; // 2^-72.

pub(super) fn enclosure(family: &str, input: f64) -> [f64; 2] {
    let is_log1p = family == "log1p_f64";
    let pole = if is_log1p { -1.0 } else { 0.0 };

    if input.is_nan() || input < pole {
        return [f64::NAN; 2];
    }
    if input == pole {
        return [f64::NEG_INFINITY; 2];
    }
    if input == f64::INFINITY {
        return [f64::INFINITY; 2];
    }
    if is_log1p && input.abs() < 2.0f64.powi(-54) {
        return [input; 2];
    }
    if !is_log1p && input == 1.0 {
        return [0.0; 2];
    }

    let bits = input.to_bits();
    let is_power_of_two = if bits >> 52 == 0 {
        bits.is_power_of_two()
    } else {
        bits & ((1 << 52) - 1) == 0
    };

    if family == "log2_f64" && is_power_of_two {
        return [f64::from(binary_exponent(input)); 2];
    }

    let (ln_two, ln_ten) = constants();
    let logarithm = if is_log1p && input.abs() < 0.5 {
        series(quotient(
            DoubleDouble::from_f64(input),
            DoubleDouble::two_sum(2.0, input),
        ))
    } else {
        let value = if is_log1p {
            DoubleDouble::two_sum(1.0, input)
        } else {
            DoubleDouble::from_f64(input)
        };

        natural(value, ln_two)
    };
    let value = match family {
        "log2_f64" => quotient(logarithm, ln_two),
        "log10_f64" => quotient(logarithm, ln_ten),
        _ => logarithm,
    };
    let radius = value.hi().abs() * RELATIVE_RADIUS;

    [
        value.add_f64(-radius).value(),
        value.add_f64(radius).value(),
    ]
}

fn binary_exponent(input: f64) -> i32 {
    let bits = input.to_bits();
    let field = (bits >> 52) as i32;

    if field == 0 {
        63 - bits.leading_zeros() as i32 - 1074
    } else {
        field - 1023
    }
}

fn natural(mut input: DoubleDouble, ln_two: DoubleDouble) -> DoubleDouble {
    // Keeping near-one inputs unreduced avoids subtracting two approximate ln(2)s.
    let mut exponent = 0;

    if !(0.5..=2.0).contains(&input.hi()) {
        if input.hi() < f64::MIN_POSITIVE {
            input = input.scale(2.0f64.powi(52));
            exponent = -52;
        }

        let shift = binary_exponent(input.hi());
        input = input.scale(2.0f64.powi(-shift));
        exponent += shift;
    }

    let ratio = quotient(input.add_f64(-1.0), input.add_f64(1.0));

    series(ratio).add(ln_two.mul(DoubleDouble::from_f64(f64::from(exponent))))
}

/// Three residual corrections, with the product residual retained by two-prod.
fn quotient(numerator: DoubleDouble, denominator: DoubleDouble) -> DoubleDouble {
    let first = numerator.hi() / denominator.hi();
    let residual = numerator.sub(denominator.mul(DoubleDouble::from_f64(first)));
    let second = residual.hi() / denominator.hi();
    let residual = residual.sub(denominator.mul(DoubleDouble::from_f64(second)));

    DoubleDouble::two_sum(first, second).add_f64(residual.hi() / denominator.hi())
}

fn series(ratio: DoubleDouble) -> DoubleDouble {
    let square = ratio.mul(ratio);
    let mut power = ratio;
    let mut sum = DoubleDouble::zero();

    for index in 0..64 {
        sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
        power = power.mul(square);
    }

    sum.scale(2.0)
}

fn constants() -> (DoubleDouble, DoubleDouble) {
    static LOGARITHMS: OnceLock<(DoubleDouble, DoubleDouble)> = OnceLock::new();

    *LOGARITHMS.get_or_init(|| {
        let ln_two = series(DoubleDouble::from_f64(1.0).div_f64(3.0));
        let ln_ten = series(DoubleDouble::from_f64(1.0).div_f64(9.0))
            .add(ln_two.mul(DoubleDouble::from_f64(3.0)));

        (ln_two, ln_ten)
    })
}

pub(super) fn boundary_values() -> Vec<f64> {
    let mut values = super::boundary_values();
    let anchors: [f64; 12] = [
        -1.0,
        -0.5,
        0.5,
        1.0,
        2.0,
        10.0,
        2.0f64.powi(-54),
        2.0f64.powi(53),
        f64::MIN_POSITIVE,
        f64::MAX,
        std::f64::consts::SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
    ];

    for anchor in anchors {
        for bits in (anchor.to_bits() - 4)..=(anchor.to_bits() + 4) {
            values.push(f64::from_bits(bits));
            values.push(-f64::from_bits(bits));
        }
    }

    values
}
