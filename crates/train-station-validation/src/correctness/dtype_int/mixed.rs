//! Mixed-dtype rows of the binary integer families: the promotion table observed through
//! `add`, `sub`, `mul` and the comparisons, in both operand orders, and the pairs that have no
//! common dtype or that combine an integer with a float where an explicit cast is still needed.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::binary::{Op, scenario};
use crate::correctness::dtype_int::values::{boundary, integer_element, pattern};
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::Wide;

/// Pairs of dtypes that promote to an integer dtype (Bool takes part as U8). `bool` with `i8` or
/// `i16` is the recorded divergence from LibTorch (the i16 promotion divergence).
const PROMOTING: [(&str, &str); 17] = [
    ("i32", "i64"),
    ("i8", "u8"),
    ("u8", "i32"),
    ("u16", "i8"),
    ("i16", "u8"),
    ("u32", "i64"),
    ("i64", "u64"),
    ("u64", "i128"),
    ("u16", "u128"),
    ("i8", "i128"),
    ("u8", "bool"),
    ("bool", "i8"),
    ("i16", "bool"),
    ("i32", "u32"),
    ("i16", "i64"),
    ("u8", "u16"),
    ("bool", "i128"),
];

/// A dimensioned operand and a rank-zero one of another integer dtype (ATen's `result_type`: the
/// rank-zero operand does not outrank the dimensioned one inside the integer category, so the
/// dimensioned dtype wins and the scalar wraps into it). `bool` as the vector with an `i8` scalar
/// promotes by the table to `i16` (the i16 promotion divergence: LibTorch gives `i8`); `u128` and `i128` have no LibTorch
/// dtype.
const RANK_ZERO: [(&str, &str); 14] = [
    ("i32", "i64"),
    ("i64", "i32"),
    ("u8", "i64"),
    ("i8", "u8"),
    ("u8", "i8"),
    ("i16", "u32"),
    ("u16", "i64"),
    ("i8", "bool"),
    ("u8", "bool"),
    ("bool", "i16"),
    ("bool", "i8"),
    ("bool", "u8"),
    ("i64", "u128"),
    ("u128", "i128"),
];

/// Pairs with no common dtype: an unsigned 128-bit integer with a signed one.
const NO_RULE: [(&str, &str); 4] = [
    ("u128", "i8"),
    ("i8", "u128"),
    ("u128", "i128"),
    ("i64", "u128"),
];

/// An integer against a float, for the operations that still ask for an explicit cast (the
/// bitwise family; the comparisons, `div_trunc` and `fmod` promote and have rows of their
/// own, `float_compare` and `float_quotient`).
const FLOAT_OPERANDS: [(&str, &str); 4] = [
    ("i32", "f32"),
    ("f32", "i64"),
    ("u128", "f32"),
    ("bool", "f32"),
];

/// The second operand's elements the operation accepts (no zero divisor, no `MIN / -1`).
fn accepted(op: Op, dtype: &str, elements: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    if op.divides() {
        super::fallible::safe_operand(op, dtype, &elements)
    } else {
        elements
    }
}

pub(super) fn all_pairs(op: Op, name: &str, dtypes: (&'static str, &'static str)) -> Scenario {
    let (first, second) = dtypes;
    let (left, right) = (boundary(first), accepted(op, second, boundary(second)));

    scenario(
        op,
        name,
        Operand::new("left", first, &[left.len(), 1], &left),
        Operand::new("right", second, &[1, right.len()], &right),
    )
}

pub(super) fn vectors(op: Op, name: &str, dtypes: (&'static str, &'static str)) -> Scenario {
    let (first, second) = dtypes;
    let (left, right) = (
        pattern(first, 33, 5),
        accepted(op, second, pattern(second, 33, 6)),
    );

    scenario(
        op,
        name,
        Operand::new("left", first, &[33], &left),
        Operand::new("right", second, &[33], &right),
    )
}

/// Scalars of dtype `scalar` for a vector of dtype `vector`: the limits of the scalar's range and
/// `2^bits(vector) + 5`, which wraps to 5 in the vector's dtype. A divisor must stay nonzero in
/// the dtype it is converted to.
#[allow(clippy::too_many_arguments)]
fn scalars(op: Op, vector: &str, scalar: &'static str, scalar_is_divisor: bool) -> Vec<Vec<u8>> {
    if scalar == "bool" {
        return if scalar_is_divisor {
            vec![vec![1]]
        } else {
            vec![vec![0], vec![1]]
        };
    }

    let (vector_entry, scalar_entry) = (numeric(vector), numeric(scalar));
    let spec = scalar_entry.int_spec().expect("an integer dtype");
    let target = vector_entry.int_spec().expect("an integer dtype");
    let mut values = vec![
        Wide::max_of(spec),
        Wide::min_of(spec),
        Wide::power_of_two(target.bits).add(Wide::from_u128(5)),
        Wide::from_u128(3),
    ];
    values.retain(|value| value.fits(spec));
    if scalar_is_divisor {
        values.retain(|value| {
            let converted = if op == Op::Div {
                *value
            } else {
                value.wrapped(target)
            };
            !value.is_zero() && !converted.is_zero() && *value != Wide::from_i128(-1)
        });
    }

    let mut seen = std::collections::HashSet::new();
    values
        .into_iter()
        .map(|value| integer_element(scalar_entry, value))
        .filter(|element| seen.insert(element.clone()))
        .collect()
}

/// The rank-zero rows of `op`: a vector against a scalar of another integer dtype, in both
/// operand orders, over several scalars.
fn rank_zero_rows(op: Op) -> Vec<Scenario> {
    let mut out = Vec::new();
    for (vector, scalar) in RANK_ZERO {
        for scalar_first in [false, true] {
            let divisor_is_scalar = !scalar_first;
            let elements = |count: usize| {
                let values = pattern(vector, count, 11);
                // The vector as a divisor stays nonzero and not minus one.
                if op.divides() && scalar_first {
                    accepted(op, vector, values)
                } else {
                    values
                }
            };

            for (index, element) in scalars(op, vector, scalar, op.divides() && divisor_is_scalar)
                .into_iter()
                .enumerate()
            {
                let values = elements(9);
                let tensor = Operand::new("vector", vector, &[values.len()], &values);
                let single = Operand::new("scalar", scalar, &[], &[element]);

                let (left, right, order) = if scalar_first {
                    (single, tensor, "scalar_vector")
                } else {
                    (tensor, single, "vector_scalar")
                };

                out.push(scenario(
                    op,
                    &format!("rank_zero_{vector}_{scalar}_{order}_{index}"),
                    left,
                    right,
                ));
            }
        }
    }
    out
}

/// The mixed rows of `op`.
pub(super) fn rows(op: Op) -> Vec<Scenario> {
    let mut out = Vec::new();
    out.extend(rank_zero_rows(op));

    for dtypes in PROMOTING {
        for (suffix, pair) in [("", dtypes), ("_swapped", (dtypes.1, dtypes.0))] {
            out.push(all_pairs(op, &format!("mixed_{}{suffix}", pair.1), pair));
            out.push(vectors(op, &format!("mixed_vec_{}{suffix}", pair.1), pair));
        }
    }

    for dtypes in NO_RULE {
        out.push(vectors(op, &format!("no_rule_{}", dtypes.1), dtypes));
    }

    if op.compares() {
        out.extend(super::float_compare::rows(op));
    } else if super::float_quotient::judges(op) {
        out.extend(super::float_quotient::rows(op));
    } else if op.integral_only() {
        for (first, second) in FLOAT_OPERANDS {
            let operand = |name: &str, dtype: &'static str| {
                if dtype == "f32" {
                    Operand::new(
                        name,
                        dtype,
                        &[2],
                        &[1.0f32.to_le_bytes().to_vec(), 2.5f32.to_le_bytes().to_vec()],
                    )
                } else {
                    Operand::new(name, dtype, &[2], &pattern(dtype, 2, 9))
                }
            };

            out.push(scenario(
                op,
                &format!("float_compare_{second}"),
                operand("left", first),
                operand("right", second),
            ));
        }
    }
    out
}
