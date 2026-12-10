//! Comparisons with a floating operand: an integer or Bool against `f32` or `f64`, and `f32`
//! against `f64`. Both operands are converted to the dtype of ATen's `result_type` (the float;
//! an integer rounds to nearest even, an `f64` rank-zero operand of an `f32` vector rounds to
//! `f32`) and compared there by the IEEE relations of the host language: NaN is unordered
//! (only `ne` holds), signed zeros are equal. The expectation never calls the library; LibTorch
//! is compared wherever it has both operand dtypes.

use super::grid;
use super::{Expect, Operand, Scenario};
use crate::correctness::dtype_int::binary::Op;
use crate::correctness::dtype_int::mixed::{all_pairs, vectors};
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::{Class, Mode, Numeric, numeric, verdict};
use crate::correctness::oracle::int_promote::result_type;

/// Operand pairs with a floating dtype, in the order of the operation's arguments. The integer
/// dtypes cover each width class; `u128` has no LibTorch dtype (oracle only).
pub(super) const PAIRS: [(&str, &str); 18] = [
    ("i32", "f32"),
    ("f32", "i64"),
    ("u128", "f32"),
    ("bool", "f32"),
    ("u8", "f32"),
    ("i16", "f32"),
    ("f32", "f64"),
    ("f64", "f32"),
    ("f64", "f64"),
    ("i64", "f64"),
    ("f64", "i64"),
    ("i32", "f64"),
    ("u64", "f64"),
    ("bool", "f64"),
    ("f64", "u8"),
    ("i128", "f64"),
    ("u32", "f32"),
    ("f32", "u16"),
];

/// A dimensioned vector and a rank-zero scalar of another dtype with a float involved: the
/// scalar does not outrank the vector inside its category (`f32` vector with an `f64` scalar
/// compares in `f32`), a float scalar outranks an integer vector.
pub(super) const RANK_ZERO: [(&str, &str); 8] = [
    ("f32", "f64"),
    ("f64", "f32"),
    ("i32", "f32"),
    ("i64", "f64"),
    ("f32", "i64"),
    ("f64", "i32"),
    ("bool", "f32"),
    ("f32", "bool"),
];

/// Dtypes LibTorch 2.14 holds both as operand and for the conversion.
pub(super) const TORCH_OPERANDS: [&str; 8] =
    ["bool", "i8", "u8", "i16", "i32", "i64", "f32", "f64"];

/// Whether `entry` is a floating dtype.
pub(super) fn is_float(entry: &Numeric) -> bool {
    matches!(entry.class, Class::Float(_))
}

/// The operand element converted to the float dtype `common`, as ATen's cast does.
pub(super) fn converted(entry: &Numeric, common: &Numeric, element: &[u8]) -> Vec<u8> {
    match (is_float(entry), common.name) {
        (true, name) if name == entry.name => element.to_vec(),
        (true, "f64") => f64::from(f32::from_le_bytes(element.try_into().expect("four bytes")))
            .to_le_bytes()
            .to_vec(),
        (true, _) => (f64::from_le_bytes(element.try_into().expect("eight bytes")) as f32)
            .to_le_bytes()
            .to_vec(),
        (false, _) => {
            verdict(entry, common, Mode::Truncate, element).expect("an integer converts to a float")
        }
    }
}

/// Whether `op` holds between two values of one type, by the IEEE relations.
fn holds<T: PartialOrd>(op: Op, left: T, right: T) -> bool {
    match op {
        Op::Eq => left == right,
        Op::Ne => left != right,
        Op::Lt => left < right,
        Op::Le => left <= right,
        Op::Gt => left > right,
        Op::Ge => left >= right,
        _ => unreachable!("a comparison"),
    }
}

/// The Bool byte of `op` on one pair of elements already converted to `common`.
#[allow(clippy::too_many_arguments)]
fn decide(op: Op, common: &Numeric, left: &[u8], right: &[u8]) -> u8 {
    let truth = if common.name == "f32" {
        let value = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().expect("four bytes"));
        holds(op, value(left), value(right))
    } else {
        let value = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().expect("eight bytes"));
        holds(op, value(left), value(right))
    };

    u8::from(truth)
}

/// The expectation of the comparison `op` on two operands of which at least one is a float.
#[allow(clippy::too_many_arguments)]
pub(super) fn scenario(op: Op, name: &str, left: Operand, right: Operand) -> Scenario {
    let (first, second) = (numeric(left.dtype()), numeric(right.dtype()));
    let zero = (left.view_shape().is_empty(), right.view_shape().is_empty());
    let common = result_type(first, second, zero)
        .filter(|entry| is_float(entry))
        .expect("a comparison with a float has a floating common dtype");

    let (left_shape, right_shape) = (left.view_shape(), right.view_shape());
    let shape = grid::broadcast_shape(&left_shape, &right_shape);
    let (left_elements, right_elements) = (left.logical(), right.logical());

    let bytes = (0..shape_numel(&shape))
        .map(|position| {
            let left_bytes = &left_elements[grid::broadcast_source(position, &left_shape, &shape)];
            let right_bytes =
                &right_elements[grid::broadcast_source(position, &right_shape, &shape)];
            decide(
                op,
                common,
                &converted(first, common, left_bytes),
                &converted(second, common, right_bytes),
            )
        })
        .collect();

    let agrees = [first, second]
        .iter()
        .all(|entry| TORCH_OPERANDS.contains(&entry.name));

    Scenario::new(
        (format!("{}_{name}", first.name), first.name),
        (vec![left, right], Vec::new()),
        (Expect::Value { shape, bytes }, agrees),
    )
}

/// Up to `count` elements of the dtype's boundary list, evenly spread.
pub(super) fn sample(dtype: &str, count: usize) -> Vec<Vec<u8>> {
    let all = boundary(dtype);
    let step = all.len().div_ceil(count).max(1);
    all.into_iter().step_by(step).collect()
}

/// Scalars of `dtype` that decide the rounding rules: the exact values just above `2^24` and
/// `2^53`, a decimal fraction, a NaN and a negative zero (floats), the integer limits.
pub(super) fn scalars(dtype: &str) -> Vec<Vec<u8>> {
    let entry = numeric(dtype);
    match entry.class {
        Class::Bool => vec![vec![0], vec![1]],
        Class::Float(_) if dtype == "f32" => [0.1f32, 16_777_217.0, f32::NAN, -0.0, 3.0]
            .iter()
            .map(|value| value.to_le_bytes().to_vec())
            .collect(),
        Class::Float(_) => [0.1f64, 9_007_199_254_740_993.0, f64::NAN, -0.0, 3.0]
            .iter()
            .map(|value| value.to_le_bytes().to_vec())
            .collect(),
        Class::Complex(_) => panic!("a complex dtype is not an operand of the float scalars"),
        Class::Int(_) => {
            let all = boundary(dtype);
            let mut picked = vec![all[0].clone(), all[1].clone(), all[all.len() / 2].clone()];
            picked.extend([all[all.len() - 1].clone(), all[all.len() - 4].clone()]);
            picked.dedup();
            picked
        }
    }
}

/// The rank-zero rows: a vector against each scalar in both operand orders. The vector holds a
/// spread of its boundary values and the scalar converted into the vector's dtype, so the
/// comparison is equal after the rounding the result dtype rule implies.
fn rank_zero_rows(op: Op) -> Vec<Scenario> {
    let mut out = Vec::new();
    for (vector, scalar) in RANK_ZERO {
        for (index, element) in scalars(scalar).into_iter().enumerate() {
            let mut values = sample(vector, 11);
            let (vector_entry, scalar_entry) = (numeric(vector), numeric(scalar));

            // The scalar as the vector's dtype holds it: a float rounds, an integer truncates.
            let own = if is_float(vector_entry) {
                Some(converted(scalar_entry, vector_entry, &element))
            } else {
                verdict(scalar_entry, vector_entry, Mode::Truncate, &element).ok()
            };
            values.extend(own);

            let tensor = Operand::new("vector", vector, &[values.len()], &values);
            let single = Operand::new("scalar", scalar, &[], &[element]);

            for scalar_first in [false, true] {
                let (left, right, order) = if scalar_first {
                    (single.clone(), tensor.clone(), "scalar_vector")
                } else {
                    (tensor.clone(), single.clone(), "vector_scalar")
                };

                out.push(scenario(
                    op,
                    &format!("float_rank_zero_{vector}_{scalar}_{order}_{index}"),
                    left,
                    right,
                ));
            }
        }
    }

    out
}

/// A vector pair whose second operand equals the first after the conversion, differs by one unit
/// in the last place, or is unrelated, in rotation: every ordering of a pair occurs.
fn related(op: Op, dtypes: (&'static str, &'static str), length: usize) -> Scenario {
    let (first, second) = dtypes;
    let (left_entry, right_entry) = (numeric(first), numeric(second));
    let left = super::values::pattern(first, length, 21);
    let unrelated = super::values::pattern(second, length, 22);

    let right: Vec<Vec<u8>> = left
        .iter()
        .zip(&unrelated)
        .enumerate()
        .map(|(index, (own, other))| {
            if index % 3 == 2 {
                return other.clone();
            }

            let near = if is_float(right_entry) {
                Some(converted(left_entry, right_entry, own))
            } else {
                verdict(left_entry, right_entry, Mode::Truncate, own).ok()
            };

            near.map_or_else(
                || other.clone(),
                |mut near| {
                    if index % 3 == 1 {
                        near[0] = near[0].wrapping_add(1);
                    }
                    near
                },
            )
        })
        .collect();

    scenario(
        op,
        &format!("float_compare_related_{length}_{first}_{second}"),
        Operand::new("left", first, &[length], &left),
        Operand::new("right", second, &[length], &right),
    )
}

/// Pairs that also run at a length the worker schedules split (every ISA kernel is forced on it).
pub(super) const LARGE: [(&str, &str); 4] = [
    ("f64", "f64"),
    ("f32", "f64"),
    ("i64", "f64"),
    ("i32", "f32"),
];

/// The rows of the comparison `op` with a floating operand. The vector rows are re-run under
/// every registered kernel of the pair's common dtype and must agree bit for bit.
pub(super) fn rows(op: Op) -> Vec<Scenario> {
    let mut out = rank_zero_rows(op);
    for dtypes in PAIRS {
        let second = dtypes.1;
        out.push(all_pairs(op, &format!("float_compare_{second}"), dtypes));
        out.push(vectors(op, &format!("float_compare_vec_{second}"), dtypes).invariant());
        out.push(related(op, dtypes, 33).invariant());
    }
    for dtypes in LARGE {
        out.push(related(op, dtypes, 100_003).invariant());
    }

    out
}
