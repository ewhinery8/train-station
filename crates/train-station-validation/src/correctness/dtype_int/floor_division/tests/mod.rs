//! Source-independent integer expectations, fault sensitivity and actual candidate checks.

use std::collections::HashSet;

use train_station::ErrorKind;

use super::{matches, rows};
use crate::correctness::dtype_int::binary::{self, Op};
use crate::correctness::dtype_int::tests::floor_remainder::Outcome;
use crate::correctness::dtype_int::{Expect, grid};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::{IntSpec, Wide};
use crate::correctness::oracle::int_logic;
use crate::worker::process::encode_tensor_bytes;

#[test]
#[allow(clippy::print_stdout)]
fn floor_division_covers_every_width_promotion_rank_and_layout() {
    let rows = rows();
    let names: HashSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(names.len(), rows.len());
    assert_eq!(rows.len(), 820);
    assert_eq!(rows.iter().filter(|row| row.no_native_dtype).count(), 128);

    for dtype in [
        "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        for suffix in [
            "boundary_pairs",
            "sign_cases",
            "scalar_left",
            "scalar_right",
            "transposed",
            "offset",
            "expanded",
            "empty",
            "large_zero_worker2",
            "zero_with_one",
            "high_rank",
        ] {
            assert!(
                rows.iter()
                    .any(|row| row.name == format!("floor_division_int_{dtype}_{suffix}")),
                "{dtype} {suffix}"
            );
        }
    }

    assert!(
        rows.iter()
            .any(|row| row.inputs.iter().any(|input| input.0 == "bool"))
    );
    assert!(rows.iter().any(|row| row.inputs[0].0 != row.inputs[1].0
        && matches!(
            row.expected,
            Outcome::Error {
                kind: ErrorKind::Dtype,
                ..
            }
        )));
    assert!(rows.iter().any(|row| row.inputs[0].1.is_empty()));
    assert!(rows.iter().any(|row| row.inputs[1].1.is_empty()));

    println!(
        "floor_division rows={} independent_only={}",
        rows.len(),
        rows.iter().filter(|row| row.no_native_dtype).count()
    );
}

#[test]
fn floor_division_exact_sign_and_extreme_values_never_use_a_float_roundtrip() {
    assert_eq!(grid::broadcast_shape(&[0, 3], &[1, 3]), vec![0, 3]);
    assert_eq!(grid::broadcast_shape(&[1, 3], &[0, 3]), vec![0, 3]);

    for bits in [8, 16, 32, 64, 128] {
        let spec = IntSpec { bits, signed: true };
        for (left, right, want) in [
            (7, 2, 3),
            (-7, 2, -4),
            (7, -2, -4),
            (-7, -2, 3),
            (-6, 3, -2),
            (0, -5, 0),
            (-1, 5, -1),
        ] {
            assert_eq!(
                int_logic::floor_quotient(Wide::from_i128(left), Wide::from_i128(right)),
                Some(Wide::from_i128(want))
            );
        }

        let minimum = Wide::min_of(spec);
        let quotient = int_logic::floor_quotient(minimum, Wide::from_i128(-1)).unwrap();
        assert!(!quotient.fits(spec));
        assert_eq!(quotient.wrapped(spec), minimum);
        assert_eq!(int_logic::floor_quotient(minimum, Wide::ZERO), None);
    }

    for spec in [
        IntSpec {
            bits: 64,
            signed: false,
        },
        IntSpec {
            bits: 128,
            signed: false,
        },
    ] {
        let maximum = Wide::max_of(spec);
        assert_eq!(
            int_logic::floor_quotient(maximum, Wide::from_u128(1)),
            Some(maximum)
        );

        let exact = int_logic::floor_quotient(maximum, Wide::from_u128(3)).unwrap();
        let remainder = maximum.sub(exact.mul(Wide::from_u128(3)));
        assert!(remainder >= Wide::ZERO && remainder < Wide::from_u128(3));
    }

    let value = 9_007_199_254_740_993i128;
    assert_ne!((value as f64) as i128, value);
    assert_eq!(
        int_logic::floor_quotient(Wide::from_i128(value), Wide::from_u128(1)),
        Some(Wide::from_i128(value))
    );
}

#[test]
fn floor_division_zero_refuses_and_minimum_wraps_in_both_expectations() {
    for (suffix, index) in [
        ("zero_first_33", 0),
        ("zero_lowest_of_two_33", 17),
        ("large_zero_worker2", 60_000),
    ] {
        let row = rows()
            .iter()
            .find(|row| row.name == format!("floor_division_int_i32_{suffix}"))
            .unwrap();

        assert_eq!(
            row.expected,
            Outcome::Error {
                kind: ErrorKind::Execution,
                index: Some(index)
            }
        );
        assert_eq!(row.expected, row.native);
    }

    for (dtype, width) in [("i8", 1), ("i16", 2), ("i32", 4), ("i64", 8), ("i128", 16)] {
        let row = rows()
            .iter()
            .find(|row| {
                row.name == format!("floor_division_int_{dtype}_min_over_minus_one_last_33")
            })
            .unwrap();

        let Outcome::Value { bytes, .. } = &row.expected else {
            panic!("MIN/-1 is defined")
        };
        assert_eq!(row.expected, row.native);

        let minimum = Wide::min_of(numeric(dtype).int_spec().unwrap())
            .to_bytes(numeric(dtype).int_spec().unwrap());
        assert_eq!(&bytes[32 * width..], minimum);
    }
}

fn exact(bytes: &[u8], signed: bool) -> i128 {
    let mut wide = [if signed && bytes.last().is_some_and(|byte| byte & 0x80 != 0) {
        255
    } else {
        0
    }; 16];

    wide[..bytes.len()].copy_from_slice(bytes);
    i128::from_le_bytes(wide)
}

/// Independent primitive arithmetic is safe because these fixture widths are at most 64 bits.
#[allow(clippy::too_many_arguments)]
fn quotient(bits: u32, signed: bool, left: i128, right: i128, fault: usize) -> Option<i128> {
    let minimum = -(1i128 << (bits - 1));
    if right == 0 {
        return (fault == 4).then_some(0);
    }

    if signed && left == minimum && right == -1 {
        return (fault != 6).then_some(minimum);
    }

    let truncated = left / right;
    let floor = if left % right != 0 && (left < 0) != (right < 0) {
        truncated - 1
    } else {
        truncated
    };

    Some(match fault {
        1 => truncated,
        2 => (left as f64 / right as f64).floor() as i128,
        3 => {
            if floor < 0 {
                -floor
            } else {
                floor
            }
        }
        _ => floor,
    })
}

#[test]
#[allow(clippy::print_stdout)]
fn floor_division_oracle_rejects_truncation_float_roundtrip_sign_failure_and_overflow_faults() {
    let mut checked = 0;
    let mut rejected = [0usize; 6];

    for row in binary::family(Op::DivFloor) {
        let [left, right] = [&row.operands[0], &row.operands[1]];
        let entry = numeric(left.dtype());
        let Some(spec) = entry.int_spec() else {
            continue;
        };

        if left.dtype() != right.dtype() || spec.bits > 64 || left.dtype() == "bool" {
            continue;
        }

        // A refused broadcast has no element to divide; its refusal is a candidate row below.
        if matches!(
            row.expect,
            Expect::Error {
                kind: ErrorKind::Shape,
                ..
            }
        ) {
            continue;
        }

        let shapes = [left.view_shape(), right.view_shape()];
        let shape = grid::broadcast_shape(&shapes[0], &shapes[1]);
        let values = [left.logical(), right.logical()];

        for fault in 0..=6 {
            let mut bytes = Vec::new();
            let mut error = None;

            for position in 0..shape_numel(&shape) {
                let read = |slot: usize| {
                    exact(
                        &values[slot][grid::broadcast_source(position, &shapes[slot], &shape)],
                        spec.signed,
                    )
                };
                match quotient(spec.bits, spec.signed, read(0), read(1), fault) {
                    Some(value) => bytes.extend_from_slice(&value.to_le_bytes()[..entry.width()]),
                    None => {
                        error.get_or_insert(position);
                    }
                }
            }

            if fault == 5 {
                error = error.map(|index| index + 1);
            }

            let got = match error {
                Some(index) => Expect::Error {
                    kind: ErrorKind::Execution,
                    index: Some(index),
                },
                None => Expect::Value {
                    shape: shape.clone(),
                    bytes,
                },
            };

            if fault == 0 {
                assert_eq!(got, row.expect, "{}", row.name);
                checked += 1;
            } else {
                rejected[fault - 1] += usize::from(got != row.expect);
            }
        }
    }

    assert_eq!(checked, 405);
    assert_eq!(rejected, [52, 32, 62, 152, 152, 16]);
    println!("floor_division independent_checked={checked} rejected_faults={rejected:?}");
}

#[test]
#[allow(clippy::print_stdout)]
fn floor_division_candidate_answers_every_integer_mixed_and_float_row() {
    let (mut values, mut refused, mut rejected, mut shaped) = (0, 0, 0, 0);

    for row in rows() {
        let inputs = row.fixture.import().unwrap();

        match &row.expected {
            Outcome::Value { .. } => {
                let output = inputs[0]
                    .div_floor(&inputs[1])
                    .unwrap_or_else(|error| panic!("{}: {error}", row.name));
                assert!(
                    matches(
                        &row.expected,
                        output.dtype().name(),
                        &output
                            .shape()
                            .iter()
                            .map(|&dim| dim as u64)
                            .collect::<Vec<_>>(),
                        &encode_tensor_bytes(&output).unwrap()
                    ),
                    "{}",
                    row.name
                );
                assert!(inputs.iter().all(|input| input.grad().is_none()));
                values += 1;
            }
            Outcome::Error { kind, index } => {
                let outcome = inputs[0]
                    .div_floor(&inputs[1])
                    .map_err(crate::contract::operation_error)
                    .and_then(|output| encode_tensor_bytes(&output));
                let error = outcome.unwrap_err();
                assert_eq!(error.operation_kind(), Some(*kind), "{} {error}", row.name);
                let error = error.to_string();
                if *kind == ErrorKind::Dtype {
                    refused += 1;
                } else if *kind == ErrorKind::Shape {
                    assert!(index.is_none(), "{}", row.name);
                    shaped += 1;
                } else {
                    assert!(
                        error.ends_with(&format!("index {}", index.unwrap())),
                        "{} {error}",
                        row.name
                    );
                    rejected += 1;
                }
            }
        }
    }

    assert_eq!((values, refused, rejected, shaped), (615, 5, 180, 20));
    assert_eq!(
        crate::worker::RecipeId::from_contract("div_floor_int", "1.0.0"),
        Some(crate::worker::RecipeId::DivFloor)
    );
    assert!(crate::correctness::dtype_int::FAMILIES.contains(&"div_floor_int"));

    println!(
        "floor_division candidate_values={values} dtype_refusals={refused} execution_rejections={rejected} shape_refusals={shaped}"
    );
}

#[test]
fn floor_division_sibling_integer_tables_keep_their_value_and_empty_contracts() {
    use crate::correctness::dtype_int::Operand;

    for dtype in [
        "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        let spec = numeric(dtype).int_spec().unwrap();
        let values = [7, 6, if spec.signed { -7 } else { 5 }]
            .map(|value| Wide::from_i128(value).to_bytes(spec));
        let divisors = [2, 3, 2].map(|value| Wide::from_i128(value).to_bytes(spec));

        for op in [Op::DivTrunc, Op::Rem, Op::FloorRem] {
            for empty in [false, true] {
                let left = if empty {
                    Operand::new("left", dtype, &[0, 3], &[])
                } else {
                    Operand::new("left", dtype, &[3], &values)
                };
                let right = Operand::new("right", dtype, &[1, 3], &divisors);
                let scenario = binary::scenario(op, "floor_control", left, right);

                let fixture =
                    crate::correctness::dtype_int::operand::fixture(&scenario.operands).unwrap();
                let inputs = fixture.import().unwrap();

                let output = match op {
                    Op::DivTrunc => inputs[0].div_trunc(&inputs[1]),
                    Op::Rem => inputs[0].fmod(&inputs[1]),
                    Op::FloorRem => inputs[0].remainder(&inputs[1]),
                    _ => unreachable!(),
                }
                .unwrap();

                let Expect::Value { shape, bytes } = scenario.expect else {
                    panic!("a value control")
                };

                assert_eq!(output.shape(), shape, "{dtype} {op:?} empty={empty}");
                assert_eq!(
                    encode_tensor_bytes(&output).unwrap(),
                    bytes,
                    "{dtype} {op:?} empty={empty}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::print_stdout)]
fn floor_division_candidate_requested_float_gradients_are_present_zeros_at_each_budget() {
    use train_station::runtime::CpuExecutionOptions;
    use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

    for workers in [1, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let (mut gradients, mut undefined) = (0, 0);
            let (mut independent_gradients, mut independent_undefined) = (0, 0);

            for row in rows() {
                let Outcome::Value { dtype, shape, float_width, .. } = &row.expected else {
                    continue;
                };
                if *float_width == 0 {
                    continue;
                }

                let slots = row.inputs.iter().enumerate().fold(0u8, |mask, (slot, (dtype, _))| {
                    mask | if matches!(*dtype, "f32" | "f64") { 1 << slot } else { 0 }
                });

                for special in [false, true] {
                    for demand in (1..=slots).filter(|mask| mask & !slots == 0) {
                        let inputs: Vec<_> = row.fixture.import().unwrap().into_iter().enumerate()
                            .map(|(slot, tensor)| {
                                tensor.requires_grad(demand & (1 << slot) != 0).unwrap()
                            }).collect();

                        let output = inputs[0].div_floor(&inputs[1]).unwrap();

                        let values = (0..shape.iter().product()).map(|index| {
                            if special {
                                [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.][index % 4]
                            } else {
                                [1.3, -2.7, 0.35, -0.9][index % 4]
                            }
                        });

                        let seed = if *dtype == "f32" {
                            Tensor::from_iter(values.map(|value| value as f32), shape)
                        } else {
                            Tensor::from_iter(values, shape)
                        }.unwrap();
                        output.backward_with(BackwardOptions::new().with_seed(seed)).unwrap();

                        for (slot, input) in inputs.iter().enumerate() {
                            if demand & (1 << slot) == 0 {
                                assert!(input.grad().is_none(), "{} slot{slot}", row.name);
                                undefined += 1;
                                independent_undefined += usize::from(row.no_native_dtype);
                            } else {
                                let gradient = input.grad().unwrap();
                                assert_eq!(gradient.shape(), input.shape(), "{} slot{slot}", row.name);
                                assert_eq!(gradient.dtype(), input.dtype(), "{} slot{slot}", row.name);
                                let bytes = encode_tensor_bytes(&gradient).unwrap();
                                assert!(bytes.iter().all(|byte| *byte == 0), "{} slot{slot}", row.name);
                                gradients += 1;
                                independent_gradients += usize::from(row.no_native_dtype);
                            }
                        }
                    }
                }
            }

            assert_eq!((gradients, undefined), (500, 352));
            assert_eq!((independent_gradients, independent_undefined), (12, 12));
            assert_eq!((gradients - independent_gradients, undefined - independent_undefined), (488, 340));

            println!("floor_division candidate_budget={workers} requested_zeros={gradients} undefined={undefined} independent_only_gradients={independent_gradients} independent_only_undefined={independent_undefined}");
        });
    }
}

#[test]
fn floor_division_structure_checker_rejects_same_width_dtype_and_shape_faults() {
    let expected = Outcome::Value {
        dtype: "i32",
        shape: vec![1],
        bytes: 7i32.to_le_bytes().to_vec(),
        float_width: 0,
    };

    let bytes = 7i32.to_le_bytes();
    assert!(matches(&expected, "i32", &[1], &bytes));
    assert!(!matches(&expected, "u32", &[1], &bytes));
    assert!(!matches(&expected, "f32", &[1], &bytes));
    assert!(!matches(&expected, "i32", &[], &bytes));
    assert!(!matches(&expected, "i32", &[1], &bytes[..3]));
}
