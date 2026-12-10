//! Shape rows of `add_int`,
//! `sub_int`, `mul_int`, `div_int` (true division, an `f32` result, IEEE at a zero divisor),
//! `div_trunc_int` (the quotient of the operand dtype, a zero divisor and `MIN / -1` rejected,
//! so its value rows divide by operands the quotient accepts and two more rows plant the
//! rejection at a position of the broadcast result), and `remainder_int` (zero rejected,
//! `MIN % -1 = 0`) and `fmod_int` (zero rejected, `MIN % -1 = 0`, dividend sign) and
//! `div_floor_int` (zero rejected, the approved `MIN / -1 = MIN` wrap, floor of the quotient).
//! These supplement the length, broadcast and offset rows: rank nine (above the
//! inline rank of eight) with a size-one axis on each side, four empty shapes (a `0` against a
//! `1` at either side, inside a matrix, and a rank-zero operand against an empty one) and the
//! invalid broadcast the call refuses before any element is computed, at a small length and at
//! a length every worker count splits. The expectation is the exact element-wise value from
//! `binary::scenario`; the refusal is a `Shape` error that LibTorch raises too wherever it has
//! the dtype. Integer and Bool arithmetic has no derivative, so exact rejection takes the place
//! of a seeded gradient here.

use train_station::ErrorKind;

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::binary::{Op, scenario};
use crate::correctness::dtype_int::fallible::safe_operand;
use crate::correctness::dtype_int::values::pattern;
use crate::correctness::oracle::int_cast::{Class, numeric};
use crate::correctness::oracle::int_exact::Wide;

/// Rank nine, size-one axes on both sides: 12 elements each, 72 in the result.
pub(super) const RANK9_LEFT: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
pub(super) const RANK9_RIGHT: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];

/// A length every worker count splits, and one element more: the shapes never match.
pub(super) const TEAM_LENGTH: usize = 100_003;

/// The empty shapes: a `0` extent against `1` (one axis), a trailing `0` against a `1` inside a
/// matrix, a leading `0` against a `1` and a rank-zero operand against an empty matrix.
pub(super) const EMPTY: [(&str, &[usize], &[usize]); 4] = [
    ("empty_vector_one", &[0], &[1]),
    ("empty_inner_one", &[2, 0], &[2, 1]),
    ("empty_outer_one", &[0, 3], &[1, 3]),
    ("empty_scalar_left", &[], &[0, 2]),
];

#[allow(clippy::too_many_arguments)]
fn operand(name: &str, dtype: &str, shape: &[usize], values: &[Vec<u8>]) -> Operand {
    let count: usize = shape.iter().product();
    Operand::new(name, dtype, shape, &values[..count])
}

/// The refusal of an invalid broadcast: the `Shape` error of the call, not of an element.
#[allow(clippy::too_many_arguments)]
pub(super) fn refusal(
    op: Op,
    name: &str,
    dtype: &'static str,
    shapes: [&[usize]; 2],
    seed: u64,
) -> Scenario {
    let len = |shape: &[usize]| shape.iter().product::<usize>();
    let left = pattern(dtype, len(shapes[0]).max(1), seed);
    let right = pattern(dtype, len(shapes[1]).max(1), seed + 1);

    let row = Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (
            vec![
                operand("left", dtype, shapes[0], &left),
                operand("right", dtype, shapes[1], &right),
            ],
            Vec::new(),
        ),
        (
            Expect::Error {
                kind: ErrorKind::Shape,
                index: None,
            },
            false,
        ),
    );

    if libtorch_answers(op.base(), dtype) {
        row.torch_error()
    } else {
        row.agrees()
    }
}

/// The rows of one operation on one dtype: rank nine, four empty shapes and two refusals. A
/// quotient that rejects a zero divisor divides by operands it accepts here. `div_trunc`,
/// `div_floor`, `remainder` and `fmod` also plant a zero divisor and `MIN / -1` in the broadcast result.
pub(super) fn rows(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let left = pattern(dtype, 36, 90);
    let mut right = pattern(dtype, 36, 91);

    if matches!(op, Op::DivTrunc | Op::DivFloor | Op::Rem | Op::FloorRem) {
        right = safe_operand(op, dtype, &right);
    }

    let mut out = vec![scenario(
        op,
        "rank9",
        operand("left", dtype, &RANK9_LEFT, &left),
        operand("right", dtype, &RANK9_RIGHT, &right),
    )];

    for (name, left_shape, right_shape) in EMPTY {
        out.push(scenario(
            op,
            name,
            operand("left", dtype, left_shape, &left),
            operand("right", dtype, right_shape, &right),
        ));
    }

    if matches!(op, Op::DivTrunc | Op::DivFloor | Op::Rem | Op::FloorRem) {
        out.extend(rejection_rows(op, dtype, &left, &right));
    }

    out.push(refusal(op, "invalid_broadcast", dtype, [&[2], &[3]], 92));
    out.push(refusal(
        op,
        "invalid_team",
        dtype,
        [&[TEAM_LENGTH], &[TEAM_LENGTH - 1]],
        93,
    ));

    out
}

/// Integer boundaries inside the rank-nine broadcast: a zero divisor, and (for a signed dtype)
/// `MIN / -1` with both operands planted at the same logical position (`MIN % -1` is zero and
/// `div_floor` wraps to `MIN`).
/// A rejection names the lowest logical result position, derived by `scenario` from the broadcast,
/// not an operand's storage position. Bool is left to the dtype refusal of `scenario`.
#[allow(clippy::too_many_arguments)]
fn rejection_rows(
    op: Op,
    dtype: &'static str,
    left: &[Vec<u8>],
    right: &[Vec<u8>],
) -> Vec<Scenario> {
    let entry = numeric(dtype);
    if entry.class == Class::Bool {
        return Vec::new();
    }

    let spec = entry.int_spec().expect("an integer dtype");
    let element = |value: i128| Wide::from_i128(value).to_bytes(spec);

    let mut zero_divisor = right.to_vec();
    zero_divisor[7] = element(0);
    zero_divisor[3] = element(0);

    let mut out = vec![scenario(
        op,
        "rank9_zero_divisor",
        operand("left", dtype, &RANK9_LEFT, left),
        operand("right", dtype, &RANK9_RIGHT, &zero_divisor),
    )];

    if spec.signed {
        let mut minimum = left.to_vec();
        minimum[9] = Wide::min_of(spec).to_bytes(spec);
        let mut minus_one = right.to_vec();
        minus_one[5] = element(-1);

        out.push(scenario(
            op,
            "rank9_min_over_minus_one",
            operand("left", dtype, &RANK9_LEFT, &minimum),
            operand("right", dtype, &RANK9_RIGHT, &minus_one),
        ));
    }

    out
}

#[cfg(test)]
mod tests;
