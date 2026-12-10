//! Scenario tables of the binary integer families: `add_int`, `sub_int`, `mul_int`, the six
//! comparisons, `div_int`, `div_trunc_int`, `fmod_int`, the bitwise family and the shifts
//! (`bitwise_not_int` is the unary row set of `fallible`). Each runs on Bool and every integer
//! dtype, then on mixed dtypes (see `mixed`). The expectation is the exact value of the
//! operation on the operands' exact values: an arithmetic result reduced modulo the result
//! dtype by the oracle's two's-complement wrap, a comparison by the exact order of the values,
//! a quotient by long division, a rejected pair (integer quotient by zero, truncating `MIN / -1`) as the
//! error at the lowest logical index, a shift by ATen's defined result. No library call is made.

pub(super) use super::op::{Cell, Op};
use train_station::ErrorKind;

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::grid;
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::{Class, Mode, Numeric, numeric, verdict};
use crate::correctness::oracle::int_exact::Wide;
use crate::correctness::oracle::int_promote::result_type;

mod rows;

pub(super) use self::rows::family;

pub(super) fn value_of(entry: &Numeric, element: &[u8]) -> Wide {
    let spec = entry.int_spec().expect("an integer dtype");
    Wide::from_bytes(element, spec.signed)
}

/// Dtypes LibTorch 2.14 has the arithmetic on (it has no `u16`, `u32` or `u64` kernels for
/// most of them, `LIBTORCH_GAPS`), Bool included.
const TORCH_INTEGERS: [&str; 6] = ["bool", "i8", "u8", "i16", "i32", "i64"];

/// Whether LibTorch computes the same dtype and values: both operand dtypes and the common
/// dtype of the pair are ones it has the operation on. Two Bools take part where LibTorch's
/// result is the workspace's (`add` and `mul` are Bool, a comparison, true division and the
/// bitwise family); a Bool with another dtype takes part everywhere LibTorch computes a pair
/// (`sub` has no value row with a Bool operand: both sides raise, `sub_check`). Both shifts
/// promote like the bitwise family and the shim returns ATen's promoted result.
fn torch_agrees(op: Op, operands: [&Numeric; 2], common: &Numeric) -> bool {
    let [left, right] = operands;
    if left.name == right.name {
        return libtorch_answers(op.base(), left.name);
    }

    let operands_agree = [left, right]
        .iter()
        .all(|entry| TORCH_INTEGERS.contains(&entry.name));

    if op == Op::Div {
        // The result is `f32` either way; LibTorch converts each operand to it.
        return operands_agree && libtorch_answers(op.base(), left.name);
    }

    operands_agree
        && TORCH_INTEGERS.contains(&common.name)
        && libtorch_answers(op.base(), common.name)
}

fn has_bool_operand(first: &Numeric, second: &Numeric) -> bool {
    first.class == Class::Bool || second.class == Class::Bool
}

/// The error row of a pair the operation rejects for its dtypes (no common dtype, a float
/// where only integers divide, Bool where the operation has none).
fn dtype_error(identity: (String, &'static str), call: (Vec<Operand>, Vec<u8>)) -> Scenario {
    Scenario::new(
        identity,
        call,
        (
            Expect::Error {
                kind: ErrorKind::Dtype,
                index: None,
            },
            false,
        ),
    )
}

/// The dtype both operands are converted to (ATen's `result_type`, which a rank-zero operand
/// does not outrank inside its category), or `None` when the pair has no common dtype.
fn common_of(operands: [&'static Numeric; 2], zero: (bool, bool)) -> Option<&'static Numeric> {
    let [first, second] = operands;
    result_type(first, second, zero).filter(|entry| entry.int_spec().is_some())
}

/// Whether ATen's `promoteTypes` is asked for the two different dtypes of a shift, a bitwise
/// operation or an integer comparison and has
/// no promotion for them (`u16`, `u32` and `u64` with any other dtype): the operands are of one
/// rank class, or the dimensioned one is Bool. A rank-zero operand beside a dimensioned integer is
/// not converted by ATen, so that pair has the dimensioned dtype.
fn shift_pair_refused(operands: [&Numeric; 2], zero: (bool, bool)) -> bool {
    let [first, second] = operands;
    let unsigned = |entry: &Numeric| matches!(entry.name, "u16" | "u32" | "u64");

    if first.name == second.name || !(unsigned(first) || unsigned(second)) {
        return false;
    }

    let dimensioned = if zero.0 { second } else { first };
    zero.0 == zero.1 || dimensioned.class == Class::Bool
}

/// The dtype of the result and its oracle spec, or `None` for a pair the operation refuses.
fn result_of(
    op: Op,
    operands: [&'static Numeric; 2],
    zero: (bool, bool),
) -> Option<&'static Numeric> {
    let [first, second] = operands;

    if op == Op::Sub && has_bool_operand(first, second) {
        return None; // a difference refuses any Bool operand (`sub_check`)
    }
    if (op.shifts() || op.compares() || op.bitwise_pair()) && shift_pair_refused(operands, zero) {
        return None;
    }

    let promoted = common_of(operands, zero)?;
    let both_bool = first.class == Class::Bool && second.class == Class::Bool;

    match op {
        _ if op.compares() => Some(numeric("bool")),
        Op::Div => Some(numeric("f32")),
        Op::DivTrunc
        | Op::DivFloor
        | Op::Rem
        | Op::FloorRem
        | Op::Sub
        | Op::ShiftLeft
        | Op::ShiftRight
            if both_bool =>
        {
            None
        }
        // Two Bools stay Bool, as in PyTorch: `add` is the logical or and `mul` the logical
        // and; `sub` has no Bool form.
        Op::Add | Op::Mul | Op::And | Op::Or | Op::Xor if both_bool => Some(first),
        _ => Some(promoted),
    }
}

/// The dtype of the result of `op` on two operands, or `None` for a pair the operation refuses.
#[cfg(test)]
pub(super) fn result_dtype(op: Op, left: &Operand, right: &Operand) -> Option<&'static str> {
    let (first, second) = (numeric(left.dtype()), numeric(right.dtype()));
    let zero = (left.view_shape().is_empty(), right.view_shape().is_empty());
    let floating = [first, second]
        .iter()
        .any(|entry| super::float_compare::is_float(entry));
    if super::float_quotient::judges(op) && floating {
        return super::float_quotient::common_float(first, second, zero).map(|entry| entry.name);
    }

    result_of(op, [first, second], zero).map(|entry| entry.name)
}

/// The value of an operand element converted to the common dtype: an integer wraps (two's
/// complement), as ATen's cast of a rank-zero operand does; any promotion that widens keeps it.
fn converted(entry: &Numeric, common: &Numeric, element: &[u8]) -> Wide {
    let value = value_of(entry, element);
    match common.int_spec() {
        Some(spec) if entry.name != common.name => value.wrapped(spec),
        _ => value,
    }
}

/// The element of `op` on one pair: a value (the result dtype's bytes) or the rejection.
fn element(op: Op, entries: [&Numeric; 4], bytes: (&[u8], &[u8])) -> Cell {
    let [first, second, result, common] = entries;

    if op == Op::Div {
        let convert = |entry: &Numeric, element: &[u8]| -> f32 {
            let bytes = verdict(entry, numeric("f32"), Mode::Exact, element)
                .expect("an integer converts to f32");
            f32::from_le_bytes(bytes.try_into().expect("four bytes"))
        };
        let quotient = convert(first, bytes.0) / convert(second, bytes.1);
        return Cell::Value(quotient.to_le_bytes().to_vec());
    }

    // A comparison reads exact values, so its spec (Bool's) is not used; a shift reads the
    // count in its own dtype and the first operand's width.
    let spec = result.int_spec().expect("an integer result");

    if result.class == Class::Bool && matches!(op, Op::Add | Op::Mul) {
        let (left, right) = (
            !value_of(first, bytes.0).is_zero(),
            !value_of(second, bytes.1).is_zero(),
        );
        return Cell::Value(vec![u8::from(if op == Op::Add {
            left | right
        } else {
            left & right
        })]);
    }

    let (left, right) = (
        converted(first, common, bytes.0),
        converted(second, common, bytes.1),
    );

    match op.cell(spec, left, right) {
        Cell::Value(value) if op.compares() => Cell::Value(value[..1].to_vec()),
        other => other,
    }
}

/// The expectation of `op` on two operands, with LibTorch compared where it agrees.
#[allow(clippy::too_many_arguments)]
pub(super) fn scenario(op: Op, name: &str, left: Operand, right: Operand) -> Scenario {
    let (first, second) = (numeric(left.dtype()), numeric(right.dtype()));
    let floating = [first, second]
        .iter()
        .any(|entry| super::float_compare::is_float(entry));

    if op.compares() && floating {
        return super::float_compare::scenario(op, name, left, right);
    }
    if super::float_quotient::judges(op) && floating {
        return super::float_quotient::scenario(op, name, left, right);
    }

    let identity = (format!("{}_{name}", first.name), first.name);
    let call = (vec![left.clone(), right.clone()], Vec::new());
    let zero = (left.view_shape().is_empty(), right.view_shape().is_empty());

    let Some(result) = result_of(op, [first, second], zero) else {
        // An integer with a float combines bitwise only after an explicit cast (a comparison,
        // a quotient and a fmod promote, `float_compare` and `float_quotient`); an unsigned
        // 128-bit integer with a signed one has no common dtype; Bool has no integer quotient,
        // fmod or shift. Arithmetic with a float promotes (the F32 matrix's).
        let floats = [first, second]
            .iter()
            .any(|entry| matches!(entry.class, Class::Float(_)));
        assert!(!floats || op.integral_only());
        let row = dtype_error(identity, call);
        // LibTorch refuses a Bool quotient, fmod or shift too: not a divergence.
        // Two Bools have no difference in PyTorch either (`sub_check`): the reference raises
        // the same typed error (the shim classifies ATen's refusal as `Dtype`).
        // LibTorch refuses a floating operand of the bitwise family too (its kernels exist for
        // Bool and the integers only): the reference raises the same typed error, so the row
        // is a supported domain whose ATen refusal is observed, not a divergence.
        let bitwise = matches!(op, Op::And | Op::Or | Op::Xor);
        let both_bool = first.class == Class::Bool && second.class == Class::Bool;
        // `sub` with any Bool operand is refused by LibTorch whatever the other dtype is: the
        // reference raises the same typed error wherever it has both dtypes (no 128-bit one).
        let has_torch_dtypes = [first, second]
            .iter()
            .all(|entry| !matches!(entry.name, "i128" | "u128"));

        return if op == Op::Sub && has_bool_operand(first, second) && has_torch_dtypes {
            row.torch_error()
        } else if both_bool
            || ((op.shifts() || op.compares() || (bitwise && !floats)) && has_torch_dtypes)
        {
            row.agrees()
        } else if bitwise
            && floats
            && [first, second]
                .iter()
                .all(|entry| libtorch_answers(op.base(), entry.name))
        {
            row.torch_error()
        } else {
            row
        };
    };

    let common = common_of([first, second], zero).unwrap_or(result);
    let shape = grid::broadcast_shape(&left.view_shape(), &right.view_shape());
    let (left_shape, right_shape) = (left.view_shape(), right.view_shape());
    let (left_elements, right_elements) = (left.logical(), right.logical());

    let mut bytes = Vec::new();
    let mut rejection = None;

    for position in 0..shape_numel(&shape) {
        let left_element = &left_elements[grid::broadcast_source(position, &left_shape, &shape)];
        let right_element = &right_elements[grid::broadcast_source(position, &right_shape, &shape)];

        match element(
            op,
            [first, second, result, common],
            (left_element, right_element),
        ) {
            Cell::Value(value) => bytes.extend(value),
            rejected => {
                let by_zero = matches!(rejected, Cell::ZeroDivisor);
                let (index, all_zero) = rejection.get_or_insert((position, true));
                debug_assert!(*index <= position);
                *all_zero &= by_zero;
            }
        }
    }

    if let Some((index, all_zero)) = rejection {
        let row = Scenario::new(
            identity,
            call,
            (
                Expect::Error {
                    kind: ErrorKind::Execution,
                    index: Some(index),
                },
                false,
            ),
        );

        // A zero divisor is an error in LibTorch's recipe too (its reference is checked); a
        // truncating `MIN / -1` or an invalid shift count is the workspace's own rule.
        let torch_error = all_zero
            && op.divides()
            && [first, second]
                .iter()
                .all(|entry| libtorch_answers(op.base(), entry.name))
            && first.class != Class::Bool
            && second.class != Class::Bool;

        return if torch_error { row.torch_error() } else { row };
    }

    // The result dtype differs from LibTorch's only for a Bool vector with an `i8` or a Bool with
    // an `i16` that promotes by the table to `i16` (LibTorch gives the signed dtype: the i16 promotion divergence). A
    // divergent row is not compared with LibTorch.
    let bool_involved = first.class == Class::Bool || second.class == Class::Bool;
    let both_bool = first.class == Class::Bool && second.class == Class::Bool;
    let promoted_differs = bool_involved
        && !both_bool
        && common.name == "i16"
        && [first, second].iter().any(|entry| entry.name == "i8");

    let diverges = match op {
        Op::Maximum
        | Op::Minimum
        | Op::Add
        | Op::Mul
        | Op::And
        | Op::Or
        | Op::Xor
        | Op::ShiftLeft
        | Op::ShiftRight
        | Op::DivTrunc
        | Op::DivFloor
        | Op::Rem
        | Op::FloorRem => promoted_differs,
        _ => false,
    };

    let agrees = !diverges && torch_agrees(op, [first, second], common);

    // True division (IEEE at a zero divisor) publishes `f32`; a NaN agrees with any NaN.
    let expect = (Expect::Value { shape, bytes }, agrees);
    let row = Scenario::new(identity, call, expect).float_result(if op == Op::Div { 4 } else { 0 });

    if diverges { row.divergent() } else { row }
}
