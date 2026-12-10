//! `div_trunc`, `fmod` (the truncating `fmod`) and the floor `remainder` with a floating operand: an integer or
//! Bool against `f32` or `f64`, and `f32` against `f64`. Both operands are converted to the
//! dtype of ATen's `result_type` (the float; an integer rounds to nearest even, an `f64`
//! rank-zero operand of an `f32` vector rounds to `f32`) and the operation runs there with the
//! host's IEEE definitions: `trunc(a / b)` and `a % b`. The expectation never calls the library;
//! LibTorch is compared wherever it has both operand dtypes. A zero divisor (after the
//! conversion, a signed zero or an `f64` that underflows when narrowed) is no error: the
//! quotient is `+-inf` or NaN and `fmod(x, 0)` is NaN, as in LibTorch;
//! every grid, vector and rank-zero row below includes zero divisors.
//!
//! LibTorch's vectorized `fmod` answers NaN for two finite operands whose quotient overflows the
//! dtype, where `std::fmod` (the documented operation, and the workspace's) is finite
//! ([`extreme`]; probe `libtorch_vectorized_fmod_is_nan_where_the_quotient_overflows`; a zero
//! divisor is no such pair: `fmod(x, 0)` is NaN in both). Such a
//! pair is judged by the oracle only: a row holding one is not compared with LibTorch, and the
//! vector rows are split so that every in-range pair still is (`*_in_range`, `*_extreme`).

use super::grid;
use super::{Expect, Operand, Scenario};
use crate::correctness::dtype_int::binary::Op;
use crate::correctness::dtype_int::float_compare::{
    LARGE, PAIRS, RANK_ZERO, TORCH_OPERANDS, converted, is_float, sample, scalars,
};
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::{Mode, Numeric, numeric, verdict};
use crate::correctness::oracle::int_promote::result_type;

/// Whether `op` has a floating quotient or remainder rule in this table.
pub(super) const fn judges(op: Op) -> bool {
    matches!(op, Op::DivTrunc | Op::DivFloor | Op::Rem | Op::FloorRem)
}

/// The float common dtype of the pair, or `None` when it is not a float pair.
pub(super) fn common_float(
    first: &Numeric,
    second: &Numeric,
    zero: (bool, bool),
) -> Option<&'static Numeric> {
    result_type(first, second, zero).filter(|entry| is_float(entry))
}

/// The result element of `op` on two elements already converted to `common`: `trunc(a / b)` or
/// `a % b`, with the IEEE results of a zero divisor (`+-inf`, NaN).
#[allow(clippy::too_many_arguments)]
fn decide(op: Op, common: &Numeric, left: &[u8], right: &[u8]) -> Vec<u8> {
    if common.name == "f32" {
        let value = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().expect("four bytes"));
        let (dividend, divisor) = (value(left), value(right));
        let out = match op {
            Op::DivTrunc => (dividend / divisor).trunc(),
            Op::FloorRem => floor_remainder_f32(dividend, divisor),
            Op::DivFloor => crate::correctness::floor_remainder::floor_quotient(dividend, divisor),
            _ => dividend % divisor,
        };

        out.to_le_bytes().to_vec()
    } else {
        let value = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().expect("eight bytes"));
        let (dividend, divisor) = (value(left), value(right));
        let out = match op {
            Op::DivTrunc => (dividend / divisor).trunc(),
            Op::FloorRem => floor_remainder_f64(dividend, divisor),
            Op::DivFloor => crate::correctness::floor_remainder::floor_quotient(dividend, divisor),
            _ => dividend % divisor,
        };

        out.to_le_bytes().to_vec()
    }
}

/// ATen's `remainder_kernel`: the truncating `fmod`, plus the divisor when it is nonzero and on
/// the other side of zero from the divisor. A zero divisor gives NaN, as `fmod` does.
macro_rules! floor_remainder {
    ($name:ident, $float:ty) => {
        fn $name(dividend: $float, divisor: $float) -> $float {
            let modulus = dividend % divisor;
            if modulus != 0.0 && (divisor < 0.0) != (modulus < 0.0) {
                modulus + divisor
            } else {
                modulus
            }
        }
    };
}

floor_remainder!(floor_remainder_f32, f32);
floor_remainder!(floor_remainder_f64, f64);

/// Whether the pair of elements, already converted to `common`, is one LibTorch's vectorized
/// `fmod` does not answer: both finite, the divisor nonzero, and the quotient overflows the
/// dtype. Only the fmod has such pairs (the truncating quotient of the same pair is an
/// infinity in both libraries, and `fmod(x, 0)` is NaN in both).
#[allow(clippy::too_many_arguments)]
fn extreme(op: Op, common: &Numeric, left: &[u8], right: &[u8]) -> bool {
    if !matches!(op, Op::Rem | Op::FloorRem) {
        return false;
    }

    if common.name == "f32" {
        let value = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().expect("four bytes"));
        let (dividend, divisor) = (value(left), value(right));
        dividend.is_finite()
            && divisor.is_finite()
            && divisor != 0.0
            && (dividend / divisor).is_infinite()
    } else {
        let value = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().expect("eight bytes"));
        let (dividend, divisor) = (value(left), value(right));
        dividend.is_finite()
            && divisor.is_finite()
            && divisor != 0.0
            && (dividend / divisor).is_infinite()
    }
}

/// The expectation of `op` on two operands of which at least one is a float.
#[allow(clippy::too_many_arguments)]
pub(super) fn scenario(op: Op, name: &str, left: Operand, right: Operand) -> Scenario {
    let (first, second) = (numeric(left.dtype()), numeric(right.dtype()));
    let zero = (left.view_shape().is_empty(), right.view_shape().is_empty());
    let common = common_float(first, second, zero)
        .expect("a quotient with a float has a floating common dtype");

    let (left_shape, right_shape) = (left.view_shape(), right.view_shape());
    let shape = grid::broadcast_shape(&left_shape, &right_shape);
    let (left_elements, right_elements) = (left.logical(), right.logical());

    let mut bytes = Vec::new();
    let mut out_of_range = false;
    for position in 0..shape_numel(&shape) {
        let left_bytes = &left_elements[grid::broadcast_source(position, &left_shape, &shape)];
        let right_bytes = &right_elements[grid::broadcast_source(position, &right_shape, &shape)];

        let (dividend, divisor) = (
            converted(first, common, left_bytes),
            converted(second, common, right_bytes),
        );

        out_of_range |= extreme(op, common, &dividend, &divisor);
        bytes.extend(decide(op, common, &dividend, &divisor));
    }

    let identity = (format!("{}_{name}", first.name), first.name);
    let call = (vec![left, right], Vec::new());

    let agrees = !out_of_range
        && [first, second]
            .iter()
            .all(|entry| TORCH_OPERANDS.contains(&entry.name));

    Scenario::new(identity, call, (Expect::Value { shape, bytes }, agrees))
        .float_result(common.width())
}

fn pair_common(first: &'static str, second: &'static str) -> &'static Numeric {
    common_float(numeric(first), numeric(second), (false, false)).expect("a float pair")
}

/// One-dimensional rows of the element pairs `(left[i], right[i])` of `dtypes`: one row `name`,
/// or, when LibTorch cannot answer some pairs ([`extreme`]), the row `name_in_range` of the
/// others (compared with LibTorch) and the row `name_extreme` of those (oracle only). `invariant`
/// rows are re-run under every registered kernel.
#[allow(clippy::too_many_arguments)]
fn vector_rows(
    op: Op,
    name: &str,
    dtypes: (&'static str, &'static str),
    pairs: (Vec<Vec<u8>>, Vec<Vec<u8>>),
    invariant: bool,
) -> Vec<Scenario> {
    let (first, second) = dtypes;
    let (left_entry, right_entry) = (numeric(first), numeric(second));
    let common = pair_common(first, second);

    let flags: Vec<bool> = pairs
        .0
        .iter()
        .zip(&pairs.1)
        .map(|(left_bytes, right_bytes)| {
            extreme(
                op,
                common,
                &converted(left_entry, common, left_bytes),
                &converted(right_entry, common, right_bytes),
            )
        })
        .collect();

    let row = |label: String, wanted: bool| -> Option<Scenario> {
        let pick = |elements: &[Vec<u8>]| -> Vec<Vec<u8>> {
            elements
                .iter()
                .zip(&flags)
                .filter(|(_, flag)| **flag == wanted)
                .map(|(element, _)| element.clone())
                .collect()
        };

        let (left, right) = (pick(&pairs.0), pick(&pairs.1));

        (!left.is_empty()).then(|| {
            let row = scenario(
                op,
                &label,
                Operand::new("left", first, &[left.len()], &left),
                Operand::new("right", second, &[right.len()], &right),
            );
            if invariant { row.invariant() } else { row }
        })
    };

    if flags.iter().any(|flag| *flag) {
        [
            row(format!("{name}_in_range"), false),
            row(format!("{name}_extreme"), true),
        ]
        .into_iter()
        .flatten()
        .collect()
    } else {
        row(name.to_string(), false).into_iter().collect()
    }
}

/// The full grid of the boundary values of both dtypes (judged by the oracle and, where every
/// pair is in range, LibTorch), and its pairs flattened into vector rows for LibTorch.
fn all_pairs(op: Op, name: &str, dtypes: (&'static str, &'static str)) -> Vec<Scenario> {
    let (first, second) = dtypes;
    let (left, right) = (boundary(first), boundary(second));

    let mut out = vec![scenario(
        op,
        name,
        Operand::new("left", first, &[left.len(), 1], &left),
        Operand::new("right", second, &[1, right.len()], &right),
    )];

    let flat: (Vec<_>, Vec<_>) = left
        .iter()
        .flat_map(|left_element| {
            right
                .iter()
                .map(move |right_element| (left_element.clone(), right_element.clone()))
        })
        .unzip();

    if let [_, ..] = &flat.0[..]
        && matches!(op, Op::Rem | Op::FloorRem)
    {
        out.extend(vector_rows(op, &format!("{name}_flat"), dtypes, flat, true));
    }

    out
}

/// A 33-element vector pair of full-width patterns.
fn vectors(op: Op, name: &str, dtypes: (&'static str, &'static str)) -> Vec<Scenario> {
    let (first, second) = dtypes;
    let left = pattern(first, 33, 5);
    let right = pattern(second, 33, 6);
    vector_rows(op, name, dtypes, (left, right), true)
}

/// A vector pair whose second operand equals the first after the conversion (quotient one,
/// fmod zero), differs by one unit in the last place, or is unrelated, in rotation.
fn related(op: Op, dtypes: (&'static str, &'static str), length: usize) -> Vec<Scenario> {
    let (first, second) = dtypes;
    let (left_entry, right_entry) = (numeric(first), numeric(second));
    let left = pattern(first, length, 21);
    let unrelated = pattern(second, length, 22);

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

    vector_rows(
        op,
        &format!("float_quotient_related_{length}_{first}_{second}"),
        dtypes,
        (left, right),
        true,
    )
}

/// The rank-zero rows: a vector against each scalar in both operand orders, zero divisors
/// included; the vector elements LibTorch cannot answer against the scalar form their own row.
fn rank_zero_rows(op: Op) -> Vec<Scenario> {
    let mut out = Vec::new();
    for (vector, scalar) in RANK_ZERO {
        let (vector_entry, scalar_entry) = (numeric(vector), numeric(scalar));
        let common = common_float(vector_entry, scalar_entry, (false, true))
            .expect("a floating common dtype");

        for (index, element) in scalars(scalar).into_iter().enumerate() {
            let mut values = sample(vector, 11);
            values.extend(if is_float(vector_entry) {
                Some(converted(scalar_entry, vector_entry, &element))
            } else {
                verdict(scalar_entry, vector_entry, Mode::Truncate, &element).ok()
            });

            for scalar_first in [false, true] {
                let vector_values = values.clone();
                let flags: Vec<bool> = vector_values
                    .iter()
                    .map(|value| {
                        let (value, scalar) = (
                            converted(vector_entry, common, value),
                            converted(scalar_entry, common, &element),
                        );
                        if scalar_first {
                            extreme(op, common, &scalar, &value)
                        } else {
                            extreme(op, common, &value, &scalar)
                        }
                    })
                    .collect();

                let order = if scalar_first {
                    "scalar_vector"
                } else {
                    "vector_scalar"
                };
                let split = flags.iter().any(|flag| *flag);

                for wanted in [false, true] {
                    let picked: Vec<Vec<u8>> = vector_values
                        .iter()
                        .zip(&flags)
                        .filter(|(_, flag)| **flag == wanted)
                        .map(|(value, _)| value.clone())
                        .collect();

                    if picked.is_empty() {
                        continue;
                    }

                    let tensor = Operand::new("vector", vector, &[picked.len()], &picked);
                    let single =
                        Operand::new("scalar", scalar, &[], std::slice::from_ref(&element));
                    let (left, right) = if scalar_first {
                        (single, tensor)
                    } else {
                        (tensor, single)
                    };
                    let suffix = match (split, wanted) {
                        (false, _) => "",
                        (true, false) => "_in_range",
                        (true, true) => "_extreme",
                    };

                    out.push(scenario(
                        op,
                        &format!(
                            "float_quotient_rank_zero_{vector}_{scalar}_{order}_{index}{suffix}"
                        ),
                        left,
                        right,
                    ));
                }
            }
        }
    }

    out
}

/// A zero divisor in the common dtype (a signed zero, or a divisor that underflows when the
/// `f64` is narrowed): the IEEE `+-inf` or NaN quotient and the NaN `fmod`, compared with LibTorch.
fn zero_divisor_rows(op: Op) -> Vec<Scenario> {
    let f32s = |values: &[f32]| {
        values
            .iter()
            .map(|number| number.to_le_bytes().to_vec())
            .collect::<Vec<_>>()
    };
    let f64s = |values: &[f64]| {
        values
            .iter()
            .map(|number| number.to_le_bytes().to_vec())
            .collect::<Vec<_>>()
    };
    let ints = |values: &[i32]| {
        values
            .iter()
            .map(|number| number.to_le_bytes().to_vec())
            .collect::<Vec<_>>()
    };
    let operand = |name: &str, dtype: &str, elements: Vec<Vec<u8>>| {
        Operand::new(name, dtype, &[elements.len()], &elements)
    };

    vec![
        scenario(
            op,
            "float_quotient_zero_divisor_f32_f32",
            operand("left", "f32", f32s(&[1.0, 2.0, 3.0, 4.0])),
            operand("right", "f32", f32s(&[1.0, -0.0, 2.0, 0.0])),
        ),
        scenario(
            op,
            "float_quotient_zero_divisor_f64_f64",
            operand("left", "f64", f64s(&[1.0, 2.0])),
            operand("right", "f64", f64s(&[1.0, 0.0])),
        ),
        scenario(
            op,
            "float_quotient_zero_divisor_i32_f32",
            operand("left", "i32", ints(&[7, 7])),
            operand("right", "f32", f32s(&[2.0, 0.0])),
        ),
        scenario(
            op,
            "float_quotient_zero_divisor_f32_f64",
            operand("left", "f32", f32s(&[7.0, 7.0])),
            operand("right", "f64", f64s(&[2.0, -0.0])),
        ),
    ]
}

/// The rows of `op` (`div_trunc` or `fmod`) with a floating operand. The vector rows are
/// re-run under every registered kernel of the pair's common dtype and must agree bit for bit.
pub(super) fn rows(op: Op) -> Vec<Scenario> {
    let mut out = rank_zero_rows(op);
    for dtypes in PAIRS.into_iter().chain([("f32", "f32")]) {
        let second = dtypes.1;
        out.extend(all_pairs(op, &format!("float_quotient_{second}"), dtypes));
        out.extend(vectors(op, &format!("float_quotient_vec_{second}"), dtypes));
        out.extend(related(op, dtypes, 33));
    }
    for dtypes in LARGE {
        out.extend(related(op, dtypes, 100_003));
    }

    out.extend(zero_divisor_rows(op));
    if matches!(op, Op::DivTrunc | Op::FloorRem | Op::Rem) {
        out.extend(super::float_extents::rows(op));
    }

    out
}
