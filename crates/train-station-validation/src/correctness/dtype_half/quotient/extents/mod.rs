//! The shape and class rows of half `div_trunc` that the shared half fixtures leave
//! out, per half format: a result of rank nine (above the inline rank of eight) with a size-one
//! axis on each side, the four empty shapes, quotient overflow at the largest finite half (with
//! a divisor below the normal range), quotients below the normal range, and the IEEE zero,
//! infinite and NaN classes against both a divisor vector (the general class) and a rank-zero
//! divisor (the single-element class).
//!
//! These rows belong to `div_trunc` alone: the other half operations share `specs()` and are not
//! changed. The expectation is the independent oracle of `Rounding`; the native result of LibTorch
//! 2.14 `div.Tensor_mode` with `rounding_mode="trunc"` is compared on every row.

use super::{Spec, pair};
use crate::correctness::dtype_half::decode;
use crate::correctness::dtype_half::equality::Operand;

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// Rank nine: 12 elements each, 72 in the result (the shape rule of the other dtype families).
const RANK9_LEFT: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RANK9_RIGHT: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];

/// The empty shapes: a `0` extent against `1` (one axis), a trailing `0` against a `1` inside a
/// matrix, a leading `0` against a `1` and a rank-zero operand against an empty matrix.
const EMPTY: [(&str, &[usize], &[usize]); 4] = [
    ("empty_vector_one", &[0], &[1]),
    ("empty_inner_one", &[2, 0], &[2, 1]),
    ("empty_outer_one", &[0, 3], &[1, 3]),
    ("empty_scalar_left", &[], &[0, 2]),
];

/// The largest finite, smallest positive subnormal and smallest positive normal half values.
fn limits(half: &str) -> (f64, f64, f64) {
    let brain = half == "bf16";
    let (largest, normal) = if brain {
        (0x7f7f, 0x0080)
    } else {
        (0x7bff, 0x0400)
    };

    (
        decode(largest, brain),
        decode(1, brain),
        decode(normal, brain),
    )
}

/// A row of two vectors of equal length: both operands are general-class vectors.
fn vectors(half: &'static str, name: &str, left: &[f64], right: &[f64]) -> Spec {
    assert_eq!(left.len(), right.len(), "{name}");

    pair(
        format!("half_quotient_{half}_extent_{name}"),
        &Operand::new(half, &[left.len()], left),
        &Operand::new(half, &[right.len()], right),
    )
}

/// A row of a vector over a rank-zero divisor: the single-element class.
fn over_scalar(half: &'static str, name: &str, left: &[f64], divisor: f64) -> Spec {
    pair(
        format!("half_quotient_{half}_extent_{name}"),
        &Operand::new(half, &[left.len()], left),
        &Operand::new(half, &[], &[divisor]),
    )
}

fn rank9(half: &'static str) -> Spec {
    let left = [
        7.5, -7.5, 2.25, -2.25, 0.0, -0.0, 100.0, -100.0, 3.0, -3.0, 0.1, INF,
    ];
    let right = [
        2.0, -2.0, 0.5, 0.0, -0.0, 3.0, -0.25, 1.0e-3, INF, -INF, 7.0, 0.0,
    ];

    pair(
        format!("half_quotient_{half}_extent_rank9"),
        &Operand::new(half, &RANK9_LEFT, &left),
        &Operand::new(half, &RANK9_RIGHT, &right),
    )
}

fn empty(half: &'static str) -> Vec<Spec> {
    let values = [7.5, -7.5, 0.0, 1.0, -0.0, 3.0];

    EMPTY
        .iter()
        .map(|(name, left_shape, right_shape)| {
            pair(
                format!("half_quotient_{half}_extent_{name}"),
                &Operand::new(half, left_shape, &values),
                &Operand::new(half, right_shape, &values),
            )
        })
        .collect()
}

/// Quotients beyond the finite range are a signed infinity (a subnormal divisor included), the
/// largest finite value over one is unchanged; the same dividends over a rank-zero `0.5` and
/// over the subnormal take the single-element class.
fn overflow(half: &'static str) -> Vec<Spec> {
    let (largest, tiny, _) = limits(half);
    let dividends = [
        largest,
        -largest,
        0.5 * largest,
        1.0,
        -1.0,
        6.0,
        largest,
        -largest,
        largest,
        1000.0,
    ];
    let divisors = [0.5, 0.5, tiny, tiny, tiny, 3.0, -0.25, -0.25, 1.0, 3.0];

    vec![
        vectors(half, "quotient_overflow", &dividends, &divisors),
        over_scalar(half, "quotient_overflow_single_half", &dividends, 0.5),
        over_scalar(half, "quotient_overflow_single_subnormal", &dividends, tiny),
    ]
}

/// Quotients below the normal range: a subnormal quotient truncates to a zero with the sign of
/// the quotient, so do the quotients that underflow, and a subnormal over itself is one.
fn underflow(half: &'static str) -> Spec {
    let (largest, tiny, normal) = limits(half);

    vectors(
        half,
        "quotient_underflow",
        &[
            normal, -normal, tiny, -tiny, 1.0, -1.0, normal, tiny, -tiny, 0.5,
        ],
        &[
            2.0, 2.0, 2.0, 2.0, largest, largest, -3.0, tiny, tiny, normal,
        ],
    )
}

/// `0 / 0`, `x / 0`, `inf / inf`, `x / inf` and NaN with each sign of the zero and the infinity
/// against a divisor vector; the same dividends over a rank-zero zero, infinity, NaN and
/// subnormal divisor take the single-element class.
fn classes(half: &'static str) -> Vec<Spec> {
    let (_, tiny, _) = limits(half);
    let dividends = [
        0.0, -0.0, 1.0, -1.0, INF, -INF, INF, 1.0, -1.0, 0.0, NAN, 2.0, 5.5, -5.5, 0.5,
    ];
    let divisors = [
        0.0, -0.0, 0.0, -0.0, INF, INF, -INF, INF, INF, -INF, 0.0, NAN, -INF, INF, 1.0,
    ];
    let mut rows = vec![vectors(half, "quotient_classes", &dividends, &divisors)];

    for (label, divisor) in [
        ("zero", 0.0),
        ("negative_zero", -0.0),
        ("infinity", INF),
        ("negative_infinity", -INF),
        ("nan", NAN),
        ("subnormal", tiny),
    ] {
        rows.push(over_scalar(
            half,
            &format!("quotient_classes_single_{label}"),
            &dividends,
            divisor,
        ));
    }

    rows
}

/// Every extent row of both half formats.
pub(in super::super) fn specs() -> Vec<Spec> {
    let mut rows = Vec::new();

    for half in ["f16", "bf16"] {
        rows.push(rank9(half));
        rows.extend(empty(half));
        rows.extend(overflow(half));
        rows.push(underflow(half));
        rows.extend(classes(half));
    }

    rows
}

#[cfg(test)]
mod tests;
