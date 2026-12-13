//! Independent direct-trig enclosures after integer Payne-Hanek reduction.
//!
//! Sine/cosine use 24 Taylor recurrence terms on |r|<=pi/4. Their tails are
//! below 2^-220 and 2^-214 respectively (relative to r for sine). This shares
//! neither constants, reduction nor minimax coefficients with the candidate.
//! For u=2^-53, each double-double sum/product/division contributes <128u^2
//! times operand magnitudes. Fewer than 256 operations, with series absolute
//! sums <2 and no cancellation in the small sine, give <2^-88 relative error.
//! Converting the fixed-point fraction and multiplying pi/2 costs <2^-100
//! relatively. We use 2^-80 relative radius plus 2^-230 absolute reduction
//! error from `trig_reduction`; derivatives |sin'|, |cos'|<=1 propagate it.
//! Tangent divides the sine/cosine enclosures and propagates both radii with
//! denominator separation. An unresolved pole is rejected, never certified.
//! Both rounded endpoints must meet the recorded sampled ULP bound.

use super::super::super::ddouble::DoubleDouble;
use super::trig_reduction;

const RELATIVE_RADIUS: f64 = 8.271_806_125_530_277e-25; // 2^-80.
const REDUCTION_RADIUS: f64 = 5.795_634_610_449_096e-70; // 2^-230.

pub(super) fn enclosure(family: &str, input: f64) -> [f64; 2] {
    if !input.is_finite() {
        return [f64::NAN; 2];
    }

    // |sin(x)-x|<=|x|^3/6 and |tan(x)-x|<|x|^3; |cos(x)-1|<=x^2/2.
    // At |x|<2^-27 these are strictly below the appropriate rounding midpoint,
    // including subnormals. The exact shortcut also preserves signed zero.
    if input.abs() < 2.0f64.powi(-27) {
        return [if family == "cos_f64" { 1.0 } else { input }; 2];
    }

    let magnitude = input.abs();
    let (quadrant, angle) = if magnitude < 0.5 {
        (0, DoubleDouble::from_f64(magnitude))
    } else {
        trig_reduction::reduce(magnitude)
    };
    let (sine, cosine) = series(angle);
    let (mut sine, cosine) = match quadrant {
        0 => (sine, cosine),
        1 => (cosine, sine.neg()),
        2 => (sine.neg(), cosine.neg()),
        _ => (cosine.neg(), sine),
    };

    if input.is_sign_negative() {
        sine = sine.neg();
    }

    let radius = |value: DoubleDouble| value.hi().abs() * RELATIVE_RADIUS + REDUCTION_RADIUS;
    let (value, uncertainty) = match family {
        "sin_f64" => (sine, radius(sine)),
        "cos_f64" => (cosine, radius(cosine)),
        _ => {
            let denominator_radius = radius(cosine);
            let separation = cosine.hi().abs() - denominator_radius;

            assert!(
                separation > 0.0,
                "unresolved independent tangent pole: {input:e}"
            );

            let value = quotient(sine, cosine);
            let uncertainty = (radius(sine) + value.hi().abs() * denominator_radius) / separation
                + value.hi().abs() * RELATIVE_RADIUS;

            (value, uncertainty)
        }
    };

    [
        value.add_f64(-uncertainty).value(),
        value.add_f64(uncertainty).value(),
    ]
}

fn quotient(numerator: DoubleDouble, denominator: DoubleDouble) -> DoubleDouble {
    let first = numerator.hi() / denominator.hi();
    let residual = numerator.sub(denominator.mul(DoubleDouble::from_f64(first)));
    let second = residual.hi() / denominator.hi();
    let residual = residual.sub(denominator.mul(DoubleDouble::from_f64(second)));

    DoubleDouble::two_sum(first, second).add_f64(residual.hi() / denominator.hi())
}

fn series(angle: DoubleDouble) -> (DoubleDouble, DoubleDouble) {
    let negative_square = angle.mul(angle).neg();
    let mut sine_term = angle;
    let mut cosine_term = DoubleDouble::from_f64(1.0);
    let mut sine = sine_term;
    let mut cosine = cosine_term;

    for index in 1..=24 {
        sine_term = sine_term
            .mul(negative_square)
            .div_f64(f64::from((2 * index) * (2 * index + 1)));
        cosine_term = cosine_term
            .mul(negative_square)
            .div_f64(f64::from((2 * index - 1) * (2 * index)));
        sine = sine.add(sine_term);
        cosine = cosine.add(cosine_term);
    }

    (sine, cosine)
}

pub(super) fn boundary_values() -> Vec<f64> {
    let mut values = super::boundary_values();
    let half_pi = std::f64::consts::FRAC_PI_2;
    let anchors = [
        0.5,
        2.0f64.powi(-27),
        half_pi,
        std::f64::consts::PI,
        3.0 * half_pi,
        2.0f64.powi(20),
        1_647_099.0,
        2.0f64.powi(20) * half_pi,
        1.0e22,
        1.0e100,
        f64::MAX,
    ];

    for anchor in anchors {
        for bits in (anchor.to_bits() - 8)..=(anchor.to_bits() + 8) {
            values.push(f64::from_bits(bits));
            values.push(-f64::from_bits(bits));
        }
    }

    values
}
