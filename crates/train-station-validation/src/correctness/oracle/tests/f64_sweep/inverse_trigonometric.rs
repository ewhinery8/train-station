//! Independent inverse-trig enclosures, without host inverse functions or minimax coefficients.
//!
//! Arcsine uses 96 positive Taylor terms at |z|<=1/2: successive terms have ratio
//! <=1/4, so the omitted tail is <2^-192 times |z|. Half-angle identities reduce
//! the endpoint region; acos near one is 2 asin(sqrt((1-x)/2)), avoiding subtraction
//! of nearly equal angles. Those radicands are exact and >=2^-54 for non-endpoints.
//! Two Newton residual corrections refine an IEEE sqrt to double-double precision;
//! its relative input error is at most doubled after propagation through arcsine
//! (z/sqrt(1-z*z)/asin(z)<2 for |z|<=1/2).
//!
//! Arctangent uses reciprocal reduction to [0,1] followed by the half-angle ratio
//! z=t/(1+sqrt(1+t*t))<=sqrt(2)-1. Its 128-term alternating Taylor remainder is
//! <2^-325 relative to z. All reductions have bounded relative conditioning;
//! reconstruction subtracts at most pi/3 from pi/2, so amplification is <4.
//! Machin-derived pi/2 is independent of the candidate's constants.
//!
//! With u=2^-53, the error-free transforms and residual-corrected quotient/root
//! contribute <128u^2 times operand magnitudes per double-double operation.
//! Fewer than 1024 operations, recurrence propagation by at most 128, and
//! reconstruction conditioning <4 give <2^26 u^2=2^-80 relative error. We use
//! the wider radius 2^-76. Normal significant intermediates satisfy these bounds;
//! underflowed late terms/low words contribute <2^-1010 absolute, far below that
//! radius because every non-shortcut small result is >=2^-28. Both rounded
//! enclosure endpoints must satisfy the sampled ULP bound; no full-domain claim.

use super::super::super::ddouble::DoubleDouble;
use super::trig_reduction::half_pi;

const RELATIVE_RADIUS: f64 = 1.323_488_980_084_844_3e-23; // 2^-76.

pub(super) fn enclosure(family: &str, input: f64) -> [f64; 2] {
    if input.is_nan() || (family != "atan_f64" && input.abs() > 1.0) {
        return [f64::NAN; 2];
    }

    // |asin(x)-x|<|x|^3/5, |atan(x)-x|<=|x|^3/3: below 2^-27 the
    // correction is below half an ULP, including subnormals and signed zero.
    if family != "acos_f64" && input.abs() < 2.0f64.powi(-27) {
        return [input; 2];
    }

    if family == "acos_f64" && input == 1.0 {
        return [0.0; 2];
    }

    // For x>=2^54, 0<=pi/2-atan(x)<=2^-54. Machin's pi/2 is
    // 6.1232e-17 above its F64 rounding, so the whole interval rounds there.
    if family == "atan_f64" && input.abs() >= 2.0f64.powi(54) {
        return [half_pi().value().copysign(input); 2];
    }

    let value = match family {
        "asin_f64" => arcsine(input),
        "acos_f64" => arccosine(input),
        _ => arctangent(input),
    };
    let radius = value.hi().abs() * RELATIVE_RADIUS;

    [
        value.add_f64(-radius).value(),
        value.add_f64(radius).value(),
    ]
}

fn arcsine(input: f64) -> DoubleDouble {
    let magnitude = input.abs();
    let result = if magnitude <= 0.5 {
        arcsine_series(DoubleDouble::from_f64(magnitude))
    } else {
        let radicand = DoubleDouble::from_f64((1.0 - magnitude) * 0.5);
        half_pi().sub(arcsine_series(square_root(radicand)).scale(2.0))
    };

    if input.is_sign_negative() {
        result.neg()
    } else {
        result
    }
}

fn arccosine(input: f64) -> DoubleDouble {
    if input.abs() <= 0.5 {
        return half_pi().sub(arcsine(input));
    }

    let radicand = DoubleDouble::from_f64((1.0 - input.abs()) * 0.5);
    let complement = arcsine_series(square_root(radicand)).scale(2.0);

    if input > 0.0 {
        complement
    } else {
        half_pi().scale(2.0).sub(complement)
    }
}

fn arcsine_series(input: DoubleDouble) -> DoubleDouble {
    let square = input.mul(input);
    let mut term = input;
    let mut sum = term;

    for index in 1..96 {
        let odd = 2 * index - 1;
        term = term
            .mul(square)
            .mul(DoubleDouble::from_f64(f64::from(odd * odd)))
            .div_f64(f64::from(2 * index * (2 * index + 1)));
        sum = sum.add(term);
    }

    sum
}

fn arctangent(input: f64) -> DoubleDouble {
    let magnitude = input.abs();
    let reciprocal = magnitude > 1.0;
    let reduced = if reciprocal {
        quotient(
            DoubleDouble::from_f64(1.0),
            DoubleDouble::from_f64(magnitude),
        )
    } else {
        DoubleDouble::from_f64(magnitude)
    };
    let denominator = square_root(reduced.mul(reduced).add_f64(1.0)).add_f64(1.0);
    let ratio = quotient(reduced, denominator);
    let negative_square = ratio.mul(ratio).neg();
    let mut power = ratio;
    let mut sum = DoubleDouble::zero();

    for index in 0..128 {
        sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
        power = power.mul(negative_square);
    }

    let angle = sum.scale(2.0);
    let result = if reciprocal {
        half_pi().sub(angle)
    } else {
        angle
    };

    if input.is_sign_negative() {
        result.neg()
    } else {
        result
    }
}

fn square_root(input: DoubleDouble) -> DoubleDouble {
    if input.hi() == 0.0 {
        return input;
    }

    let mut root = DoubleDouble::from_f64(input.hi().sqrt());

    for _ in 0..2 {
        let residual = input.sub(root.mul(root));
        root = root.add(quotient(residual, root.scale(2.0)));
    }

    root
}

fn quotient(numerator: DoubleDouble, denominator: DoubleDouble) -> DoubleDouble {
    let first = numerator.hi() / denominator.hi();
    let residual = numerator.sub(denominator.mul(DoubleDouble::from_f64(first)));
    let second = residual.hi() / denominator.hi();
    let residual = residual.sub(denominator.mul(DoubleDouble::from_f64(second)));

    DoubleDouble::two_sum(first, second).add_f64(residual.hi() / denominator.hi())
}

/// Mathematical saved-input derivative for smooth finite |input|<=1e100, away
/// from underflow/overflow. The exact product retains cancellation near |x|=1.
/// The same conservative double-double radius covers these fewer operations.
pub(super) fn gradient_enclosure(family: &str, input: f64, seed: f64) -> [f64; 2] {
    let square = DoubleDouble::two_prod(input, input);
    let (numerator, denominator) = if family == "atan_f64" {
        (seed, square.add_f64(1.0))
    } else {
        (
            if family == "acos_f64" { -seed } else { seed },
            square_root(DoubleDouble::from_f64(1.0).sub(square)),
        )
    };
    let value = quotient(DoubleDouble::from_f64(numerator), denominator);
    let radius = value.hi().abs() * RELATIVE_RADIUS;

    [
        value.add_f64(-radius).value(),
        value.add_f64(radius).value(),
    ]
}

pub(super) fn boundary_values() -> Vec<f64> {
    let mut values = super::boundary_values();
    let anchors: [f64; 11] = [
        2.0f64.powi(-27),
        2.0f64.powi(-26),
        0.4375,
        0.5,
        0.6875,
        f64::from_bits(0x3fef_3333_0000_0000),
        1.0,
        1.1875,
        2.4375,
        2.0f64.powi(54),
        f64::MAX.sqrt(),
    ];

    for anchor in anchors {
        for bits in (anchor.to_bits() - 8)..=(anchor.to_bits() + 8) {
            values.push(f64::from_bits(bits));
            values.push(-f64::from_bits(bits));
        }
    }

    for index in 0..=4096 {
        values.push(f64::from(index) / 2048.0 - 1.0);
    }

    // Distance-to-endpoint binades complement the magnitude-spaced sweep.
    for exponent in 2..=53 {
        let below_one = 1.0 - 2.0f64.powi(-exponent);

        for input in [below_one.next_down(), below_one, below_one.next_up()] {
            values.push(input);
            values.push(-input);
        }
    }

    values
}
