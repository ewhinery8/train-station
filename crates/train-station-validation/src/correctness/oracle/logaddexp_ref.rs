//! Independent high-precision `ln(exp(a) + exp(b))` for every finite F32 pair.
//!
//! The kernel computes `larger + ln(1 + exp(-gap))`. This oracle never forms that sum: it adds
//! the two exponentials, `ln(exp(a) + exp(b))`, in double-double (about 106 bits). The
//! exponential is a Taylor series of `expm1` on `|x| <= 2^-5` followed by exact doublings
//! (`expm1(2z) = expm1(z) (expm1(z) + 2)`, `exp(2z) = exp(z)^2`), a different reduction from
//! the kernel's `n ln 2` split. The logarithm is one Newton step from the f64 `ln`.
//!
//! Near the zero crossing the logarithm of a sum close to `1` loses relative accuracy unless the
//! sum is kept as `1 + h`. For `|larger| < 0.5` the oracle therefore sums `expm1(a) + exp(b)`
//! directly and takes `ln_1p`, so a result of `1e-47` from `larger = -1e-30` keeps 14 digits.
//! For a larger operand it shifts by the nearest integer `c`, where the result is at least
//! `1e-17` in size and the double-double absolute error is negligible.
//!
//! The uncertainty is the f64 rounding of the double-double plus [`RELATIVE_ERROR`] times the
//! magnitude of the summed terms.

use crate::correctness::oracle::ddouble::DoubleDouble;

/// Relative error of the double-double chain, measured against 160-digit Decimal rows
/// (largest observed `4e-31`), with a margin of more than twenty.
const RELATIVE_ERROR: f64 = 1.0e-29;
/// `expm1` uses its Taylor series at or below this magnitude (`2^-5`), then doubles.
const SERIES_LIMIT: f64 = 0.031_25;
/// Series terms: `x^16 / 16!` is below `1e-35` at `|x| = 2^-5`.
const SERIES_TERMS: u32 = 16;
/// `exp` is below `1e-323` here, so the term cannot reach any f64 or f32 result.
const UNDERFLOW: f64 = -745.0;

/// `(value, uncertainty)` of `ln(exp(left) + exp(right))`. NaN gives `(NaN, 0)`; equal
/// infinities give the left operand; one `+inf` gives `+inf`.
pub(in crate::correctness) fn logaddexp_certified(left: f64, right: f64) -> (f64, f64) {
    if left.is_nan() || right.is_nan() {
        return (f64::NAN, 0.0);
    }
    if left.is_infinite() && left == right {
        return (left, 0.0);
    }
    if left == f64::INFINITY || right == f64::INFINITY {
        return (f64::INFINITY, 0.0);
    }

    let (larger, smaller) = if left >= right {
        (left, right)
    } else {
        (right, left)
    };

    if smaller == f64::NEG_INFINITY {
        return (larger, 0.0);
    }

    let (total, scale) = if larger.abs() < 0.5 {
        near_zero(larger, smaller)
    } else {
        shifted(larger, smaller)
    };

    (total.value(), total.lo().abs() + RELATIVE_ERROR * scale)
}

/// `|larger| < 0.5`: `ln(1 + h)` with `h = expm1(larger) + exp(smaller)`.
fn near_zero(larger: f64, smaller: f64) -> (DoubleDouble, f64) {
    let decayed = exp(DoubleDouble::from_f64(smaller));
    let sum = expm1(DoubleDouble::from_f64(larger)).add(decayed);
    let guess = sum.hi().ln_1p();
    let correction = expm1(DoubleDouble::from_f64(-guess));
    let residual = sum.add(correction).add(sum.mul(correction));
    let total = DoubleDouble::from_f64(guess)
        .add(residual)
        .add_f64(-0.5 * residual.hi() * residual.hi());

    (total, larger.abs() + decayed.hi())
}

/// `|larger| >= 0.5`: shift by the integer `c`, sum `exp(larger - c) + exp(smaller - c)` and
/// take the logarithm of a sum in `[0.6, 3.3]`.
fn shifted(larger: f64, smaller: f64) -> (DoubleDouble, f64) {
    let center = larger.round();
    let high = DoubleDouble::two_sum(larger, -center);
    let low = DoubleDouble::two_sum(smaller, -center);
    let sum = exp(high).add(exp(low));
    let guess = sum.hi().ln();
    let product = sum.mul(exp(DoubleDouble::from_f64(-guess)));
    let residual = product.sub(DoubleDouble::from_f64(1.0));
    let logarithm = DoubleDouble::from_f64(guess)
        .add(residual)
        .add_f64(-0.5 * residual.hi() * residual.hi());

    (DoubleDouble::from_f64(center).add(logarithm), 1.0)
}

/// `exp(x)` for `x <= 0.5`: `1 + expm1(x)` near zero, otherwise the square of `exp(x / 2)`.
fn exp(x: DoubleDouble) -> DoubleDouble {
    if x.hi() < UNDERFLOW {
        return DoubleDouble::zero();
    }
    if x.hi().abs() <= 0.5 {
        return DoubleDouble::from_f64(1.0).add(expm1(x));
    }

    let half = exp(x.scale(0.5));
    half.mul(half)
}

/// `exp(x) - 1` with full relative accuracy for any small `|x|` (`|x| <= 2`).
fn expm1(x: DoubleDouble) -> DoubleDouble {
    if x.hi().abs() <= SERIES_LIMIT {
        let one = DoubleDouble::from_f64(1.0);
        let mut nested = one;

        for term in (2..=SERIES_TERMS).rev() {
            nested = one.add(x.mul(nested).div_f64(f64::from(term)));
        }

        return x.mul(nested);
    }

    let half = expm1(x.scale(0.5));
    half.mul(half.add_f64(2.0))
}
