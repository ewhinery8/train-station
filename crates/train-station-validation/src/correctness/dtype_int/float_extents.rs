//! The shape and class rows of `div_trunc`,
//! `remainder` and `fmod` on `f32` and `f64` that the grid, vector and rank-zero rows of `float_quotient`
//! leave out: a result of rank nine (above the inline rank of eight) with a size-one axis on each
//! side, the four empty shapes (a `0` extent against `1`, inside a matrix, at the front, and a
//! rank-zero operand against an empty one), the refusal of an invalid broadcast, and three rows
//! of quotient classes. The `div_trunc` quotient is `trunc(a / b)` computed in the dtype, so an
//! overflowing quotient stays a signed infinity, a quotient below the normal range truncates to a
//! zero that keeps the sign of `a / b`, a quotient above the mantissa range is unchanged, and
//! `0 / 0`, `x / 0`, `inf / inf` and NaN are the IEEE results of the division with no error
//!. The floor `remainder` is the truncating `fmod` moved onto the
//! divisor's side of zero: a zero divisor, an infinite dividend or NaN gives NaN, a finite
//! dividend over an infinite divisor of the other sign gives the divisor, and an exact multiple
//! keeps the sign of the dividend; a pair whose quotient overflows is judged by the independent
//! expectation alone (the recorded vector lane exception), so both remainders add an in-range row
//! that
//! LibTorch answers. The expectation is the exact value from `float_quotient::scenario`; LibTorch
//! 2.14 (`div.Tensor_mode` with `rounding_mode="trunc"`, `remainder.Tensor`, `fmod.Tensor`) is compared on every
//! row it answers.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::binary::{Op, scenario};
use crate::correctness::dtype_int::edges::{EMPTY, RANK9_LEFT, RANK9_RIGHT, TEAM_LENGTH, refusal};

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// The finite limits of the dtype, exact in `f64`: the largest finite value, the smallest
/// positive subnormal and the smallest positive normal value.
fn limits(dtype: &str) -> (f64, f64, f64) {
    match dtype {
        "f32" => (
            f64::from(f32::MAX),
            f64::from(f32::from_bits(1)),
            f64::from(f32::MIN_POSITIVE),
        ),
        _ => (f64::MAX, f64::from_bits(1), f64::MIN_POSITIVE),
    }
}

fn elements(dtype: &str, values: &[f64]) -> Vec<Vec<u8>> {
    values
        .iter()
        .map(|&value| match dtype {
            "f32" => (value as f32).to_le_bytes().to_vec(),
            _ => value.to_le_bytes().to_vec(),
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn operand(name: &str, dtype: &str, shape: &[usize], values: &[f64]) -> Operand {
    Operand::new(name, dtype, shape, &elements(dtype, values))
}

/// A row of two vectors of equal length.
#[allow(clippy::too_many_arguments)]
fn vectors(op: Op, dtype: &'static str, name: &str, left: &[f64], right: &[f64]) -> Scenario {
    assert_eq!(left.len(), right.len(), "{name}");
    scenario(
        op,
        name,
        operand("left", dtype, &[left.len()], left),
        operand("right", dtype, &[right.len()], right),
    )
    .invariant()
}

/// Rank nine: 12 elements each, 72 in the result. Fractional, exact, negative, signed-zero,
/// zero-divisor and infinite quotients meet across the size-one axes.
fn rank9(op: Op, dtype: &'static str) -> Scenario {
    let left = [
        7.5, -7.5, 2.25, -2.25, 0.0, -0.0, 100.0, -100.0, 3.0, -3.0, 0.1, INF,
    ];
    let right = [
        2.0, -2.0, 0.5, 0.0, -0.0, 3.0, -0.25, 1.0e-3, INF, -INF, 7.0, 0.0,
    ];

    scenario(
        op,
        "float_extent_rank9",
        operand("left", dtype, &RANK9_LEFT, &left),
        operand("right", dtype, &RANK9_RIGHT, &right),
    )
}

/// The empty shapes: no element, so the result is empty at the broadcast shape.
fn empty(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let values = [7.5, -7.5, 0.0, 1.0, -0.0, 3.0];
    EMPTY
        .iter()
        .map(|(name, left_shape, right_shape)| {
            let count = |shape: &[usize]| shape.iter().product::<usize>();
            scenario(
                op,
                &format!("float_extent_{name}"),
                operand("left", dtype, left_shape, &values[..count(left_shape)]),
                operand("right", dtype, right_shape, &values[..count(right_shape)]),
            )
        })
        .collect()
}

/// Quotients beyond the finite range stay a signed infinity (a divisor below the normal range
/// included), the largest finite value divided by one is unchanged, and a quotient already above
/// the mantissa range is its own truncation.
fn overflow(op: Op, dtype: &'static str) -> Scenario {
    let (max, tiny, _) = limits(dtype);
    vectors(
        op,
        dtype,
        "float_extent_quotient_overflow",
        &[max, -max, 0.5 * max, 1.0, -1.0, 6.0, max, -max, max, 1.0e10],
        &[0.5, 0.5, tiny, tiny, tiny, 3.0, -0.25, -0.25, 1.0, 3.0],
    )
}

/// Quotients below the normal range: a subnormal quotient truncates to a zero with the sign of
/// the quotient, so do the quotients that underflow, and a subnormal over itself is one.
fn underflow(op: Op, dtype: &'static str) -> Scenario {
    let (max, tiny, normal) = limits(dtype);
    vectors(
        op,
        dtype,
        "float_extent_quotient_underflow",
        &[
            normal, -normal, tiny, -tiny, 1.0, -1.0, normal, tiny, -tiny, 0.5,
        ],
        &[2.0, 2.0, 2.0, 2.0, max, max, -3.0, tiny, tiny, normal],
    )
}

/// `0 / 0`, `x / 0`, `inf / inf`, `x / inf` and NaN, each sign of the zero and the infinity:
/// the truncation keeps an infinity, a NaN and the sign of a zero.
fn classes(op: Op, dtype: &'static str) -> Scenario {
    vectors(
        op,
        dtype,
        "float_extent_quotient_classes",
        &[
            0.0, -0.0, 1.0, -1.0, INF, -INF, INF, 1.0, -1.0, 0.0, NAN, 2.0, 5.5, -5.5, 0.5,
        ],
        &[
            0.0, -0.0, 0.0, -0.0, INF, INF, -INF, INF, INF, -INF, 0.0, NAN, -INF, INF, 1.0,
        ],
    )
}

/// The finite pairs of the overflow row whose quotient stays in range, which LibTorch's
/// vectorized remainder answers (the other pairs are oracle-only, [`super::float_quotient`]).
fn in_range(op: Op, dtype: &'static str) -> Scenario {
    let (max, _, _) = limits(dtype);
    vectors(
        op,
        dtype,
        "float_extent_quotient_in_range",
        &[max, -max, 6.0, -6.0, 1.0e10, -1.0e10, 7.5, -7.5, 0.5],
        &[1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 0.25, 0.25, max],
    )
}

/// The rows of `op` on one float dtype.
fn dtype_rows(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let mut out = vec![rank9(op, dtype)];
    out.extend(empty(op, dtype));
    out.extend([
        overflow(op, dtype),
        underflow(op, dtype),
        classes(op, dtype),
    ]);

    if matches!(op, Op::FloorRem | Op::Rem) {
        out.push(in_range(op, dtype));
    }
    out.push(refusal(
        op,
        "float_extent_invalid_broadcast",
        dtype,
        [&[2], &[3]],
        94,
    ));
    out.push(refusal(
        op,
        "float_extent_invalid_team",
        dtype,
        [&[TEAM_LENGTH], &[TEAM_LENGTH - 1]],
        95,
    ));

    out
}

/// The rows of `op` (`div_trunc`, `remainder` or `fmod`) on `f32` and on `f64`.
pub(super) fn rows(op: Op) -> Vec<Scenario> {
    assert!(
        matches!(op, Op::DivTrunc | Op::FloorRem | Op::Rem),
        "the extent rows are those of div_trunc, remainder and fmod"
    );
    ["f32", "f64"]
        .into_iter()
        .flat_map(|dtype| dtype_rows(op, dtype))
        .collect()
}

#[cfg(test)]
mod tests;
