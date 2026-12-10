//! Integer `pow` and `pow_scalar` fixtures.
//!
//! Tensor-tensor rows follow ATen `powi`: wrapping exponentiation, `0^0` is 1, and a negative
//! exponent truncates. `pow_scalar` keeps the integer dtype for an integral exponent and refuses
//! a negative or out-of-range one. A floating exponent promotes the result to F32.
//! Tagged integral attributes select the same overload in the candidate and reference.
//! `u16`, `u32`, `u64`, `i128` and `u128` tensor
//! power, and the 128-bit scalar rows, are reference gaps: LibTorch has no kernel for them.

use train_station::ErrorKind;

use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::ObligationKind;
use crate::correctness::dtype_int::{Expect, Operand, Scenario};
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::{IntSpec, Wide};

const DTYPES: &[&str] = &[
    "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    match family {
        "pow_int" => DTYPES
            .iter()
            .flat_map(|dtype| gap_when_unanswered("pow", dtype, tensor_rows(dtype)))
            .collect(),
        "pow_scalar_int" => {
            let mut rows: Vec<_> = DTYPES
                .iter()
                .flat_map(|dtype| gap_when_unanswered("pow", dtype, scalar_rows(dtype)))
                .collect();
            for exponent in [false, true] {
                for count in [0, 1, 17] {
                    rows.push(bool_scalar(exponent, count));
                }
            }
            rows
        }
        _ => Vec::new(),
    }
}

/// Every row of a dtype LibTorch cannot run is a reference gap, including error fixtures.
/// A supported or divergent row would mask that classification for the whole dtype cell.
fn gap_when_unanswered(operation: &str, dtype: &str, mut rows: Vec<Scenario>) -> Vec<Scenario> {
    if !libtorch_answers(operation, dtype) {
        for row in &mut rows {
            if row.attributes.len() == 8 && !matches!(dtype, "i128" | "u128") {
                continue;
            }
            row.kind = ObligationKind::ReferenceGap;
        }
    }
    rows
}

#[derive(Clone, Copy)]
struct Case<'a> {
    dtype: &'static str,
    name: &'a str,
    reference: bool,
}

fn tensor_rows(dtype: &'static str) -> Vec<Scenario> {
    let spec = spec_of(dtype);
    let case = |name| Case {
        dtype,
        name,
        reference: libtorch_answers("pow", dtype),
    };

    let mut rows = vec![
        pairs(case("zero_to_zero"), &[(0, 0), (1, 0), (0, 1), (2, 3)]),
        pairs(case("overflow"), &overflow_pairs(dtype)),
        pairs(case("tail"), &tail_pairs(spec.signed)).invariant(),
        empty(case("empty")),
    ];
    if spec.signed {
        rows.push(pairs(
            case("negative_exponent"),
            &[(1, -1), (-1, -1), (-1, -2), (2, -1), (0, -3)],
        ));
        rows.push(min_squared(case("min_squared")));
    }
    if dtype == "i32" {
        rows.push(broadcast(case("broadcast")));
    }

    rows
}

fn scalar_rows(dtype: &'static str) -> Vec<Scenario> {
    let bases: Vec<i128> = if spec_of(dtype).signed {
        vec![0, 1, 2, -1]
    } else {
        vec![0, 1, 2, 3]
    };
    let case = |name| Case {
        dtype,
        name,
        reference: libtorch_answers("pow", dtype),
    };

    let mut cube = scalar_value(case("cube"), 3, &bases);
    if dtype == "i32" {
        cube = cube.invariant();
    }

    let mut rows = vec![
        scalar_value(case("zero_exponent"), 0, &bases),
        scalar_value(case("one_exponent"), 1, &bases),
        cube,
        scalar_error(case("negative_exponent"), -1),
        fractional_scalar(Case {
            reference: libtorch_answers("pow_scalar", dtype),
            ..case("fractional_exponent")
        }),
        scalar_empty(case("empty")),
    ];

    if let Some(exponent) = range_exponent(dtype) {
        rows.push(scalar_error(case("out_of_range"), exponent));
    }

    rows
}

fn pairs(case: Case<'_>, values: &[(i128, i128)]) -> Scenario {
    let spec = spec_of(case.dtype);
    let shape = vec![values.len()];
    let bases: Vec<_> = values
        .iter()
        .map(|(base, _)| element(case.dtype, *base))
        .collect();
    let exponents: Vec<_> = values
        .iter()
        .map(|(_, exponent)| element(case.dtype, *exponent))
        .collect();
    let bytes = values
        .iter()
        .flat_map(|(base, exponent)| repeated_power(spec, Wide::from_i128(*base), *exponent))
        .collect();

    value_row(
        case,
        (
            vec![
                Operand::new("base", case.dtype, &shape, &bases),
                Operand::new("exponent", case.dtype, &shape, &exponents),
            ],
            Vec::new(),
        ),
        (shape, bytes),
    )
}

fn empty(case: Case<'_>) -> Scenario {
    let shape = vec![0];
    value_row(
        case,
        (
            vec![
                Operand::new("base", case.dtype, &shape, &[]),
                Operand::new("exponent", case.dtype, &shape, &[]),
            ],
            Vec::new(),
        ),
        (shape, Vec::new()),
    )
}

fn min_squared(case: Case<'_>) -> Scenario {
    let spec = spec_of(case.dtype);
    let shape = vec![1];
    let base = Wide::min_of(spec).to_bytes(spec);

    value_row(
        case,
        (
            vec![
                Operand::new("base", case.dtype, &shape, &[base]),
                Operand::new("exponent", case.dtype, &shape, &[element(case.dtype, 2)]),
            ],
            Vec::new(),
        ),
        (shape, repeated_power(spec, Wide::min_of(spec), 2)),
    )
}

fn broadcast(case: Case<'_>) -> Scenario {
    let spec = spec_of(case.dtype);
    let left = [1, 2].map(|value| element(case.dtype, value));
    let right = [1, 2, 3].map(|value| element(case.dtype, value));
    let factors = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)];
    let bytes = factors
        .into_iter()
        .flat_map(|(base, exponent)| repeated_power(spec, Wide::from_i128(base), exponent))
        .collect();

    value_row(
        case,
        (
            vec![
                Operand::new("base", case.dtype, &[2, 1], &left),
                Operand::new("exponent", case.dtype, &[1, 3], &right),
            ],
            Vec::new(),
        ),
        (vec![2, 3], bytes),
    )
}

fn scalar_value(case: Case<'_>, exponent: i32, bases: &[i128]) -> Scenario {
    let spec = spec_of(case.dtype);
    let shape = vec![bases.len()];
    let elements: Vec<_> = bases
        .iter()
        .map(|base| element(case.dtype, *base))
        .collect();
    let bytes = bases
        .iter()
        .flat_map(|base| repeated_power(spec, Wide::from_i128(*base), i128::from(exponent)))
        .collect();

    value_row(
        case,
        (
            vec![Operand::new("base", case.dtype, &shape, &elements)],
            integral_attributes(i64::from(exponent)),
        ),
        (shape, bytes),
    )
}

fn scalar_empty(case: Case<'_>) -> Scenario {
    let shape = vec![0];
    value_row(
        case,
        (
            vec![Operand::new("base", case.dtype, &shape, &[])],
            integral_attributes(2),
        ),
        (shape, Vec::new()),
    )
}

fn scalar_error(case: Case<'_>, exponent: i64) -> Scenario {
    let base = element(case.dtype, 2);
    Scenario::new(
        (format!("{}_{}", case.dtype, case.name), case.dtype),
        (
            vec![Operand::new("base", case.dtype, &[1], &[base])],
            integral_attributes(exponent),
        ),
        (
            Expect::Error {
                kind: ErrorKind::Dtype,
                index: None,
            },
            false,
        ),
    )
}

fn fractional_scalar(case: Case<'_>) -> Scenario {
    value_row(
        case,
        (
            vec![Operand::new(
                "base",
                case.dtype,
                &[1],
                &[element(case.dtype, 4)],
            )],
            2.5f64.to_le_bytes().to_vec(),
        ),
        (vec![1], 32.0f32.to_le_bytes().to_vec()),
    )
    .float_result(4)
}

fn integral_attributes(exponent: i64) -> Vec<u8> {
    [exponent.to_le_bytes().as_slice(), &[1]].concat()
}

fn bool_scalar(exponent: bool, count: usize) -> Scenario {
    let values: Vec<_> = (0..count).map(|index| vec![(index % 2) as u8]).collect();
    Scenario::new(
        (format!("bool_{exponent}_{count}"), "bool"),
        (
            vec![Operand::new("base", "bool", &[count], &values)],
            vec![u8::from(exponent), 2],
        ),
        (
            Expect::Value {
                shape: vec![count],
                bytes: if exponent {
                    values.concat()
                } else {
                    vec![1; count]
                },
            },
            true,
        ),
    )
    .invariant()
}

fn value_row(
    case: Case<'_>,
    call: (Vec<Operand>, Vec<u8>),
    expect: (Vec<usize>, Vec<u8>),
) -> Scenario {
    let (shape, bytes) = expect;
    Scenario::new(
        (format!("{}_{}", case.dtype, case.name), case.dtype),
        call,
        (Expect::Value { shape, bytes }, case.reference),
    )
}

fn overflow_pairs(dtype: &str) -> Vec<(i128, i128)> {
    match dtype {
        "i8" => vec![(3, 5), (2, 7), (2, 8)],
        "u8" => vec![(3, 5), (2, 8)],
        "i32" => vec![(2, 31), (2, 32), (3, 5)],
        _ => vec![(3, 5), (2, 8)],
    }
}

fn tail_pairs(signed: bool) -> Vec<(i128, i128)> {
    if signed {
        vec![(0, 0), (1, 1), (2, 3), (-1, 2), (3, 1), (-2, 3), (4, 2)]
    } else {
        vec![(0, 0), (1, 1), (2, 3), (1, 4), (3, 1), (2, 5), (4, 2)]
    }
}

fn range_exponent(dtype: &str) -> Option<i64> {
    match dtype {
        "i8" => Some(128),
        "u8" => Some(256),
        "i16" => Some(32_768),
        "u16" => Some(65_536),
        "i32" => Some(2_147_483_648),
        "u32" => Some(4_294_967_296),
        _ => None,
    }
}

fn spec_of(dtype: &str) -> IntSpec {
    numeric(dtype).int_spec().expect("an integer dtype")
}

fn element(dtype: &str, value: i128) -> Vec<u8> {
    Wide::from_i128(value).to_bytes(spec_of(dtype))
}

/// Wrapping exponentiation, or ATen's truncated negative-exponent rule.
fn repeated_power(spec: IntSpec, base: Wide, exponent: i128) -> Vec<u8> {
    let base = Wide::from_bytes(&base.to_bytes(spec), spec.signed);
    if exponent < 0 {
        let one = Wide::from_i128(1);
        let minus_one = Wide::from_i128(-1);
        let result = if base == one {
            one
        } else if base == minus_one {
            if exponent.rem_euclid(2) == 1 {
                minus_one
            } else {
                one
            }
        } else {
            Wide::from_i128(0)
        };
        return result.to_bytes(spec);
    }

    let mut result = Wide::from_i128(1);
    let mut remaining = exponent;
    while remaining > 0 {
        result = Wide::from_bytes(&result.mul(base).to_bytes(spec), spec.signed);
        remaining -= 1;
    }

    result.to_bytes(spec)
}

#[cfg(test)]
mod tests;
