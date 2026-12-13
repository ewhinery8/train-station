//! Extra half operand fixtures of `add`, `sub` and `mul`: the cells the shared `div_trunc` operand
//! set does not reach. They are rounding at the overflow boundary (the largest finite half plus
//! or times a value at or just under half a unit in the last place), subnormal and signed-zero
//! lanes that cancel or underflow, a broadcast of rank nine with size-one axes on both sides (the
//! shape metadata is above the inline rank), and an empty result whose extent is `0` against `1`
//! in the inner and outer position. `div` uses the subnormal, rank-nine and empty fixtures and
//! two of its own (a quotient that overflows and one that underflows to a rounded subnormal or a
//! signed zero), listed by [`div_specs`].

use crate::correctness::dtype_half::equality::Operand;
use crate::correctness::dtype_half::quotient::Spec;
use crate::correctness::dtype_half::{decode, encode};

/// The pairs of two value lists whose lengths are coprime, over one vector.
fn grid(half: &'static str, name: &str, values: (&[f64], &[f64])) -> Spec {
    let (left, right) = values;
    let count = left.len() * right.len();
    debug_assert_eq!(
        left.len().abs_diff(right.len()),
        1,
        "consecutive lengths are coprime"
    );
    Spec::of(
        format!("half_quotient_{half}_edge_{name}"),
        Operand::new(half, &[count], left),
        Operand::new(half, &[count], right),
    )
}

/// The largest finite value of `half` and its unit in the last place.
pub(super) fn largest(half: &str) -> (f64, f64) {
    let brain = half == "bf16";
    let top = if brain { 0x7f7f } else { 0x7bff };

    (
        decode(top, brain),
        decode(top, brain) - decode(top - 1, brain),
    )
}

fn overflow(half: &'static str) -> Spec {
    let (max, unit) = largest(half);
    let brain = half == "bf16";
    let below = 0.75 * unit / 2.0;
    // Five and six values pair up in thirty lanes: each value of `left` meets each of `right`.
    let left = [max, -max, max, 0.5 * max, -0.5 * max];
    let right = [
        unit / 2.0,
        -unit / 2.0,
        below,
        -below,
        1.5,
        decode(encode(1.0, brain) + 1, brain),
    ];

    grid(half, "overflow", (&left, &right))
}

fn subnormal(half: &'static str) -> Spec {
    let brain = half == "bf16";
    let tiny = decode(1, brain);
    let normal = decode(if brain { 0x0080 } else { 0x0400 }, brain);
    let left = [tiny, -tiny, 2.0 * tiny, normal, -0.0, 0.0];
    let right = [tiny, -tiny, normal, -normal, -0.0, 0.0, -2.0 * tiny];

    grid(half, "subnormal", (&left, &right))
}

/// A quotient at the top of the range: the largest finite half over one, a value just above one,
/// three quarters and one half (the last overflows), over the smallest subnormal (infinite in
/// F16, finite in BF16 where `2^133` is below the maximum).
fn quotient_overflow(half: &'static str) -> Spec {
    let (max, _) = largest(half);
    let brain = half == "bf16";
    let left = [max, -max, 0.5 * max, -0.5 * max, 1.0];
    let right = [
        0.5,
        -0.5,
        0.75,
        1.0,
        decode(encode(1.0, brain) + 1, brain),
        decode(1, brain),
    ];

    grid(half, "overflow", (&left, &right))
}

/// A quotient below the normal range: the smallest subnormals over two, three and a half (an
/// exact tie goes to the even neighbour, a signed zero, the other side a subnormal), and the
/// smallest normal over four.
fn quotient_underflow(half: &'static str) -> Spec {
    let brain = half == "bf16";
    let tiny = decode(1, brain);
    let normal = decode(if brain { 0x0080 } else { 0x0400 }, brain);
    let (max, _) = largest(half);
    let left = [tiny, 3.0 * tiny, -tiny, normal, 5.0 * tiny];
    let right = [2.0, -2.0, 3.0, 4.0, 0.5, max];

    grid(half, "underflow", (&left, &right))
}

fn rank_nine(half: &'static str) -> Spec {
    let signed = [1.5, -2.0, 0.5, -0.25, 3.0, -1.0, 0.75];
    let steps = [0.7, -3.0, 5.5, -0.0];

    // Result `[3, 2, 2, 1, 1, 1, 1, 1, 2]`: both operands have a size-one axis the other expands.
    Spec::of(
        format!("half_quotient_{half}_edge_rank9_both"),
        Operand::new(half, &[3, 1, 2, 1, 1, 1, 1, 1, 1], &signed),
        Operand::new(half, &[1, 2, 1, 1, 1, 1, 1, 1, 2], &steps),
    )
}

fn empty(half: &'static str) -> Vec<Spec> {
    let values = [1.5, -2.0, 0.5];
    [
        ("inner_left", vec![2, 0], vec![2, 1]),
        ("inner_right", vec![2, 1], vec![1, 0]),
        ("outer", vec![0, 2], vec![1, 2]),
        ("rank_zero", vec![0], vec![]),
        ("n10_large", vec![1 << 30, 1 << 30, 0], vec![]),
    ]
    .into_iter()
    .map(|(name, left, right)| {
        Spec::of(
            format!("half_quotient_{half}_edge_empty_{name}"),
            Operand::new(half, &left, &values),
            Operand::new(half, &right, &values),
        )
    })
    .collect()
}

/// The extra fixtures of the three operations that share them, for both halves.
pub(super) fn specs() -> Vec<Spec> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        rows.push(overflow(half));
        rows.push(subnormal(half));
        rows.push(rank_nine(half));
        rows.extend(empty(half));
    }

    rows
}

/// The fixtures of true `div`: its own overflow and underflow rows, and the subnormal fixture
/// (whose second operand has both signed zeros and so also gives `x / 0`, `0 / 0` and `0 / -0`),
/// rank-nine and empty fixtures it shares with the other three operations, for both halves.
pub(super) fn div_specs() -> Vec<Spec> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        rows.push(quotient_overflow(half));
        rows.push(quotient_underflow(half));
        rows.push(subnormal(half));
        rows.push(rank_nine(half));
        rows.extend(empty(half));
    }

    rows
}
