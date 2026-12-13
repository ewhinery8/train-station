//! Independent exponential reference with an explicit enclosure, not a host-libm oracle.
//!
//! `ln(2) = 2 sum (1/3)^(2k+1)/(2k+1)` (64 terms); the omitted positive tail is
//! below `2^-206`. A 40-term Taylor recurrence evaluates `exp(r)` for `|r| < 0.36`;
//! its absolute tail is below `2^-217` (below `2^-200` for the direct expm1 series
//! on `|x| < 0.5`). Neither series uses the candidate's coefficients,
//! split constants, Horner order or lane implementation.
//!
//! With `u = 2^-53`, the error-free sums/products in `DoubleDouble` leave at most
//! `32 u^2` times the operand magnitudes per add/multiply/small-integer divide.
//! The fewer than 512 operations for ln(2) give absolute error below `2^14 u^2`.
//! Reduction multiplies this by at most 2048; on `|r| < 0.36`, exp's condition number
//! is below 2. The Taylor recurrence adds less than `2^14 u^2`, and the final subtraction
//! for expm1 adds less than `32 u^2` times its operands. Thus relative error is below
//! `2^-79` (expm1 uses its direct series near zero, avoiding cancellation). We enclose
//! with `2^-74` times the unscaled result, leaving five bits for endpoint construction.
//! Underflowed series terms total less than `512 * 2^-1074`, below that radius.
//!
//! Scaling happens only after constructing both endpoints. Subnormal rounding is performed
//! in integer units of `2^-1074`, using the low word to break a tie; normal power-of-two
//! scaling is exact. The two rounded endpoints may differ: callers must satisfy BOTH,
//! rather than treating an uncertain center as correctly rounded or adding a free ULP.

use std::sync::OnceLock;

use super::super::super::ddouble::DoubleDouble;

const RELATIVE_RADIUS: f64 = 5.293_955_920_339_377e-23; // 2^-74.

/// Both possible extreme correctly rounded outputs, in increasing mathematical order.
pub(super) fn enclosure(family: &str, input: f64) -> [f64; 2] {
    if input.is_nan() {
        return [f64::NAN; 2];
    }
    if input > if family == "exp2_f64" { 1024.0 } else { 710.0 } {
        return [f64::INFINITY; 2];
    }
    if input
        < if family == "exp2_f64" {
            -1075.0
        } else {
            -746.0
        }
    {
        return [if family == "expm1_f64" { -1.0 } else { 0.0 }; 2];
    }
    if family == "expm1_f64" && input < -38.0 {
        return [-1.0; 2];
    }
    // For x<0, 1-exp(x)<|x|<2^-54 (the lower midpoint gap at one); for x>0,
    // exp(x)-1<2^-54+2^-108<2^-53 (the upper gap). exp2's correction is smaller.
    // For expm1 the relative correction |x|/2 < 2^-55 cannot change rounding.
    if input.abs() < 2.0f64.powi(-54) {
        return [if family == "expm1_f64" { input } else { 1.0 }; 2];
    }

    let logarithm = logarithm_two();
    let (value, exponent) = if family == "expm1_f64" && input.abs() < 0.5 {
        (series(DoubleDouble::from_f64(input), false), 0)
    } else {
        let exponent = if family == "exp2_f64" {
            input.round() as i32
        } else {
            (input / logarithm.hi()).round() as i32
        };
        let reduced = if family == "exp2_f64" {
            DoubleDouble::from_f64(input - f64::from(exponent)).mul(logarithm)
        } else {
            DoubleDouble::from_f64(input)
                .sub(logarithm.mul(DoubleDouble::from_f64(f64::from(exponent))))
        };
        let mut value = series(reduced, true);

        if family == "expm1_f64" {
            value = value.add_f64(-2.0f64.powi(-exponent));
        }

        (value, exponent)
    };

    // Integral exp2 is exact, including the underflow tie at -1075.
    if family == "exp2_f64" && input == input.trunc() {
        return [round_scaled(value, exponent); 2];
    }

    let radius = value.hi().abs() * RELATIVE_RADIUS;

    [
        round_scaled(value.add_f64(-radius), exponent),
        round_scaled(value.add_f64(radius), exponent),
    ]
}

fn logarithm_two() -> DoubleDouble {
    static LOGARITHM: OnceLock<DoubleDouble> = OnceLock::new();

    *LOGARITHM.get_or_init(compute_logarithm_two)
}

fn compute_logarithm_two() -> DoubleDouble {
    let third = DoubleDouble::from_f64(1.0).div_f64(3.0);
    let ninth = third.mul(third);
    let mut power = third;
    let mut sum = DoubleDouble::zero();

    for index in 0..64 {
        sum = sum.add(power.div_f64(f64::from(2 * index + 1)));
        power = power.mul(ninth);
    }

    sum.scale(2.0)
}

fn series(reduced: DoubleDouble, include_one: bool) -> DoubleDouble {
    let mut term = DoubleDouble::from_f64(1.0);
    let mut sum = if include_one {
        term
    } else {
        DoubleDouble::zero()
    };

    for divisor in 1..=40 {
        term = term.mul(reduced).div_f64(f64::from(divisor));
        sum = sum.add(term);
    }

    sum
}

/// Round once at the destination precision, even when the destination is subnormal.
fn round_scaled(value: DoubleDouble, exponent: i32) -> f64 {
    if exponent < -1021 {
        let units = value.scale(2.0f64.powi(exponent + 1074));
        let integer = units.hi().floor();
        let fraction = units.add_f64(-integer);
        let offset = fraction.sub(DoubleDouble::from_f64(0.5));
        let above = offset.hi() > 0.0 || (offset.hi() == 0.0 && offset.lo() > 0.0);
        let tie = offset.hi() == 0.0 && offset.lo() == 0.0;
        let rounded = integer + f64::from(u8::from(above || (tie && integer as u64 & 1 == 1)));

        return rounded * f64::from_bits(1);
    }

    let first = exponent / 2;

    value.value() * 2.0f64.powi(first) * 2.0f64.powi(exponent - first)
}

pub(super) fn boundary_values() -> Vec<f64> {
    let anchors: [f64; 12] = [
        709.782_712_893_384,
        -708.396_418_532_264_1,
        -744.440_071_921_381_2,
        -745.133_219_101_941_2,
        1024.0,
        -1022.0,
        -1074.0,
        -1075.0,
        -37.429_947_750_237_05, // expm1 rounds to -1.
        -38.0,
        0.5,
        2.0f64.powi(-54),
    ];
    let mut values = vec![0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];

    for anchor in anchors {
        for bits in (anchor.to_bits() - 4)..=(anchor.to_bits() + 4) {
            values.push(f64::from_bits(bits));
            values.push(-f64::from_bits(bits));
        }
    }

    values
}
