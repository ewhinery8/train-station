//! The integer floor `remainder` table: hand-checked values, the relation to the truncating
//! `fmod_int` table, planted oracle faults, and the actual core capability (the core answers the
//! floor operation on integers while `fmod` truncates).

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use train_station::ErrorKind;

use super::{Outcome, Row, rows};
use crate::correctness::dtype_int::binary::{self, Op};
use crate::correctness::dtype_int::grid;
use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::dtype_int::{Expect, Operand};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::numeric;
use crate::worker::process::encode_tensor_bytes;

mod faults;
use faults::{FAULTS, correct, pairs, rejects};

fn named(name: &str) -> &'static Row {
    rows()
        .iter()
        .find(|row| row.name == format!("floor_remainder_int_{name}"))
        .unwrap_or_else(|| panic!("no row {name}"))
}

fn bytes_of(row: &Row) -> &[u8] {
    match &row.outcome {
        Outcome::Value { bytes, .. } => bytes,
        other => panic!("{} is {other:?}", row.name),
    }
}

/// The exact value of a little-endian element of at most 64 bits.
fn exact(element: &[u8], signed: bool) -> i128 {
    let mut wide = [0u8; 16];
    wide[..element.len()].copy_from_slice(element);
    let fill = if signed && element.last().is_some_and(|byte| byte & 0x80 != 0) {
        0xff
    } else {
        0
    };
    wide[element.len()..].fill(fill);

    i128::from_le_bytes(wide)
}

fn signed_bytes<const N: usize>(values: &[i128]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes()[..N].to_vec())
        .collect()
}

#[test]
fn every_dtype_and_promotion_class_has_uniquely_named_rows() {
    let mut seen = HashSet::new();
    for row in rows() {
        assert!(seen.insert(row.name.clone()), "duplicate {}", row.name);
    }

    for dtype in HOST_DTYPES {
        let own = format!("floor_remainder_int_{dtype}_");
        let has_value_row = rows()
            .iter()
            .any(|row| row.name.starts_with(&own) && matches!(row.outcome, Outcome::Value { .. }));
        assert!(has_value_row || dtype == "bool", "{dtype}");
    }

    // Bool has no integer quotient: its one row is the typed refusal.
    assert_eq!(
        named("bool_bool_operands").outcome,
        Outcome::Error {
            kind: ErrorKind::Dtype,
            index: None
        }
    );
    assert_eq!(rows().len(), EXPECTED_ROWS);
}

/// Rows of the table (every dtype, the mixed integer pairs and the integer beside a float).
const EXPECTED_ROWS: usize = 872;

#[test]
fn signed_sign_cases_follow_the_divisor_and_unsigned_ones_do_not_change() {
    // 7 % 2, -7 % 2, 7 % -2, -7 % -2, 6 % 3, -6 % 3, 0 % 5, -1 % 5, 100 % -7, -100 % 7.
    assert_eq!(
        bytes_of(named("i8_sign_cases")),
        signed_bytes::<1>(&[1, 1, -1, -1, 0, 0, 0, 4, -5, 5])
    );
    assert_eq!(
        bytes_of(named("i64_sign_cases")),
        signed_bytes::<8>(&[1, 1, -1, -1, 0, 0, 0, 4, -5, 5])
    );
    // 7 % 2, 8 % 3, 6 % 3, 0 % 5, 1 % 5, 100 % 7.
    assert_eq!(
        bytes_of(named("u8_sign_cases")),
        signed_bytes::<1>(&[1, 2, 0, 0, 1, 2])
    );
}

#[test]
fn the_signed_minimum_over_minus_one_is_zero_and_never_rejected() {
    assert_eq!(
        bytes_of(named("i8_min_over_minus_one_first")),
        signed_bytes::<1>(&[0, 0, 0])
    );
    assert_eq!(
        bytes_of(named("i16_min_over_one_and_minus_one_alone")),
        signed_bytes::<2>(&[0, 0, 0])
    );
    let last = bytes_of(named("i32_min_over_minus_one_last_33"));
    assert_eq!(last.len(), 33 * 4);
    assert_eq!(&last[32 * 4..], 0i32.to_le_bytes());
}

#[test]
fn a_zero_divisor_rejects_the_lowest_logical_index() {
    let index = |name: &str| match &named(name).outcome {
        Outcome::Error {
            kind: ErrorKind::Execution,
            index,
        } => *index,
        other => panic!("{name}: {other:?}"),
    };

    assert_eq!(index("i32_zero_first_33"), Some(0));
    assert_eq!(index("u8_zero_last_3"), Some(2));
    // The lower of two zero divisors, not the higher, and in a later worker's partition.
    assert_eq!(index("i32_zero_lowest_of_two_33"), Some(17));
    assert_eq!(index("i16_large_zero_worker2"), Some(60_000));
    assert_eq!(index("u64_large_zero_last"), Some(100_002));
    assert!(named("i32_zero_first_33").native);
    assert!(named("i16_large_zero_worker2").invariant);
}

#[test]
fn an_integer_beside_a_float_promotes_to_the_float_and_floors_there() {
    let operands = |left: (&str, &[i128]), right: (&str, &[f32])| {
        let element = |dtype: &str, value: i128| {
            let width = numeric(dtype).width();
            value.to_le_bytes()[..width].to_vec()
        };
        let lefts: Vec<_> = left
            .1
            .iter()
            .map(|number| element(left.0, *number))
            .collect();
        let rights: Vec<_> = right
            .1
            .iter()
            .map(|number| number.to_le_bytes().to_vec())
            .collect();
        (
            Operand::new("left", left.0, &[lefts.len()], &lefts),
            Operand::new("right", right.0, &[rights.len()], &rights),
        )
    };

    let (left, right) = operands(
        ("i32", &[-7, 7, -7, 7, 6]),
        ("f32", &[3.0, -3.0, -3.0, 0.0, -3.0]),
    );
    let scenario = binary::scenario(Op::FloorRem, "float", left, right);
    let Expect::Value { bytes, .. } = &scenario.expect else {
        panic!("a float pair is a value row");
    };

    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|element| f32::from_le_bytes(*element))
        .collect();

    assert_eq!(floats[..3], [2.0, -2.0, -1.0]);
    assert!(floats[3].is_nan(), "x % 0 is NaN, not a rejection");
    // An exact multiple keeps the dividend's zero sign.
    assert_eq!(floats[4].to_bits(), 0);
    assert_eq!(scenario.float_width, 4);
}

#[test]
fn mixed_integer_pairs_convert_to_the_common_dtype_first() {
    let pair = |left: (&'static str, i128), right: (&'static str, i128)| {
        let element = |dtype: &'static str, value: i128| {
            vec![value.to_le_bytes()[..numeric(dtype).width()].to_vec()]
        };
        binary::scenario(
            Op::FloorRem,
            "mixed",
            Operand::new("left", left.0, &[1], &element(left.0, left.1)),
            Operand::new("right", right.0, &[1], &element(right.0, right.1)),
        )
    };

    // i8 beside u8 is i16: -7 % 200 is 193, where a u8 or i8 reading would differ.
    let scenario = pair(("i8", -7), ("u8", 200));
    let Expect::Value { bytes, .. } = &scenario.expect else {
        panic!("a mixed pair is a value row");
    };
    assert_eq!(*bytes, 193i16.to_le_bytes());

    // i32 beside i64 is i64.
    let scenario = pair(("i32", -7), ("i64", -3));
    let Expect::Value { bytes, .. } = &scenario.expect else {
        panic!("a mixed pair is a value row");
    };
    assert_eq!(*bytes, (-1i64).to_le_bytes());
}

/// The tables differ only where the floor rule moves a nonzero remainder across zero: floor is
/// the truncating result plus the divisor there, and equal everywhere else, so every unsigned
/// pair is equal.
#[test]
fn the_floor_table_is_the_truncating_table_moved_across_zero() {
    let truncating = binary::family(Op::Rem);
    // e03 gives every integer extent its truncating counterpart in the same table order.
    let floor = binary::family(Op::FloorRem);
    assert_eq!(truncating.len(), floor.len());

    let mut differing = 0;
    for (trunc, flo) in truncating.iter().zip(&floor) {
        assert_eq!(trunc.name, flo.name);
        let (Expect::Value { bytes: want, .. }, Expect::Value { bytes: got, .. }) =
            (&trunc.expect, &flo.expect)
        else {
            assert_eq!(trunc.expect, flo.expect, "{}", flo.name);
            continue;
        };

        let (first, second) = (&flo.operands[0], &flo.operands[1]);
        let integer_pair = first.dtype() == second.dtype()
            && !matches!(first.dtype(), "bool" | "i128" | "u128" | "f32" | "f64");
        if !integer_pair {
            continue;
        }

        let entry = numeric(first.dtype());
        let width = entry.width();
        let spec = entry.int_spec().unwrap();

        let (shape, right) = (
            grid::broadcast_shape(&first.view_shape(), &second.view_shape()),
            (second.logical(), second.view_shape()),
        );

        for position in 0..shape_numel(&shape) {
            let right_bytes = &right.0[grid::broadcast_source(position, &right.1, &shape)];
            let divisor = exact(right_bytes, spec.signed);
            let slot = position * width..(position + 1) * width;
            let (wanted, observed) = (
                exact(&want[slot.clone()], spec.signed),
                exact(&got[slot], spec.signed),
            );
            let crosses = wanted != 0 && (wanted < 0) != (divisor < 0);

            assert_eq!(
                observed,
                if crosses { wanted + divisor } else { wanted },
                "{}",
                flo.name
            );
            assert!(!crosses || spec.signed, "{} unsigned", flo.name);
            differing += usize::from(observed != wanted);
        }
    }

    assert!(differing > 0);
}

#[test]
#[allow(clippy::print_stdout)]
fn the_oracle_agrees_with_the_independent_rule_and_rejects_every_planted_fault() {
    let scenarios = binary::family(Op::FloorRem);
    let mut checked = 0;
    for scenario in &scenarios {
        if pairs(scenario).is_some() {
            assert!(!rejects(scenario, correct), "{}", scenario.name);
            checked += 1;
        }
    }

    let counts: Vec<_> = FAULTS
        .iter()
        .map(|(label, fault)| {
            let rejected = scenarios
                .iter()
                .filter(|scenario| rejects(scenario, *fault))
                .count();
            assert!(rejected > 0, "{label} is not detected");
            (*label, rejected)
        })
        .collect();

    println!("floor remainder int: checked={checked} faults={counts:?}");

    assert_eq!(checked, EXPECTED_CHECKED);
    assert_eq!(counts, EXPECTED_FAULTS);
}

const EXPECTED_CHECKED: usize = 405;
const EXPECTED_FAULTS: [(&str, usize); 6] = [
    ("truncating rule", 52),
    ("correction without the sign test", 193),
    ("unsigned read as signed", 86),
    ("float quotient", 32),
    ("minimum over minus one traps", 20),
    ("swallowed zero divisor", 152),
];

/// Whether the core's result is the table's value: dtype, shape and exact bytes, with any NaN
/// equal to any NaN of a float result.
fn matches_value(row: &Row, result: &train_station::Tensor) -> bool {
    let Outcome::Value {
        dtype,
        shape,
        bytes,
        float_width,
    } = &row.outcome
    else {
        return false;
    };

    let actual = encode_tensor_bytes(result).unwrap();
    if result.dtype().name() != *dtype || result.shape() != shape || actual.len() != bytes.len() {
        return false;
    }

    let is_nan = |element: &[u8]| match float_width {
        4 => f32::from_le_bytes(element.try_into().unwrap()).is_nan(),
        8 => f64::from_le_bytes(element.try_into().unwrap()).is_nan(),
        _ => false,
    };
    let width = (*float_width).max(1);

    actual
        .chunks(width)
        .zip(bytes.chunks(width))
        .all(|(got, want)| got == want || (is_nan(got) && is_nan(want)))
}

/// The actual core capability (d03c): `Tensor::remainder` answers every value row with the
/// independent bytes (the float result of an integer beside `f32`/`f64` agreeing on NaN), fails
/// every error row with its kind and, for a rejected pair, its lowest logical index, `%` is the
/// floor remainder, and `fmod` still truncates.
#[test]
#[allow(clippy::print_stdout)]
fn the_core_answers_integer_floor_remainder_and_fmod_still_truncates() {
    let (mut values, mut refusals, mut rejections) = (0, 0, 0);
    for row in rows() {
        let inputs = row.fixture.import().unwrap();
        let result = inputs[0].remainder(&inputs[1]);
        match &row.outcome {
            Outcome::Value { .. } => {
                let result = result.unwrap_or_else(|error| panic!("{}: {error}", row.name));
                assert!(matches_value(row, &result), "{}", row.name);
                values += 1;
            }
            Outcome::Error {
                kind: ErrorKind::Execution,
                index,
            } => {
                let error = result
                    .map_err(|error| error.to_string())
                    .and_then(|result| {
                        encode_tensor_bytes(&result)
                            .map(|_| String::new())
                            .map_err(|error| error.to_string())
                    })
                    .expect_err(&format!("{} was answered", row.name));

                if let Some(index) = index {
                    assert!(
                        error.ends_with(&format!("index {index}")),
                        "{}: {error}",
                        row.name
                    );
                }

                rejections += 1;
            }
            Outcome::Error { kind, .. } => {
                let error = result
                    .err()
                    .unwrap_or_else(|| panic!("{} was answered", row.name));
                assert_eq!(error.kind(), *kind, "{}", row.name);
                refusals += 1;
            }
        }
    }

    let sample = rows()
        .iter()
        .find(|row| row.name == "floor_remainder_int_i32_sign_cases")
        .unwrap();
    let inputs = sample.fixture.import().unwrap();
    let operator = catch_unwind(AssertUnwindSafe(|| &inputs[0] % &inputs[1]));
    let operator = operator.expect("`%` is the floor remainder");

    assert_eq!(
        encode_tensor_bytes(&operator).unwrap(),
        encode_tensor_bytes(&inputs[0].remainder(&inputs[1]).unwrap()).unwrap()
    );

    let mut truncated = 0;
    for scenario in binary::family(Op::Rem) {
        let Expect::Value { shape, bytes } = &scenario.expect else {
            continue;
        };
        if scenario.float_width != 0 || scenario.operands[0].dtype() != scenario.operands[1].dtype()
        {
            continue;
        }
        let fixture = crate::correctness::dtype_int::operand::fixture(&scenario.operands).unwrap();
        let inputs = fixture.import().unwrap();
        let result = inputs[0].fmod(&inputs[1]).unwrap();

        assert_eq!(result.shape(), shape, "{}", scenario.name);
        assert_eq!(
            encode_tensor_bytes(&result).unwrap(),
            *bytes,
            "{}",
            scenario.name
        );
        truncated += 1;
    }

    println!(
        "floor remainder int core: values={values} refusals={refusals} \
rejections={rejections} fmod_rows={truncated}"
    );

    assert_eq!(
        (values, refusals, rejections),
        (EXPECTED_VALUES, EXPECTED_REFUSALS, EXPECTED_REJECTIONS)
    );
    assert_eq!(truncated, EXPECTED_FMOD_ROWS);
}

/// The rows the core answers, refuses with a typed dtype or shape error, and rejects at a zero
/// divisor; they partition the 872 rows.
const EXPECTED_VALUES: usize = 663;
const EXPECTED_REFUSALS: usize = 29;
const EXPECTED_REJECTIONS: usize = 180;
const EXPECTED_FMOD_ROWS: usize = 306;

/// The `remainder_int` family is the d03a table plus the one observed default dispatch: the same
/// 872 expectations are the validated scenarios, filed under the portable floor kernel.
#[test]
fn the_remainder_int_family_validates_every_d03a_row() {
    let scenarios = crate::correctness::dtype_int::scenarios("remainder_int");
    assert_eq!(scenarios.len(), rows().len() + 1);
    assert_eq!(
        crate::correctness::dtype_int::ledger_path("remainder_int"),
        "remainder_int_cpu_portable"
    );
    assert_eq!(
        crate::correctness::dtype_int::catalog_operation("remainder_int"),
        "remainder"
    );
    let contract = crate::correctness::dtype_int::contract_of("remainder_int")
        .expect("the remainder_int contract");
    assert_eq!(
        contract.failure_behavior(),
        train_station::operation::FailureBehavior::ContentFallible
    );
    assert_eq!(contract.name(), "remainder_int");
    let cases = crate::correctness::dtype_int::family_cases("remainder_int").unwrap();
    assert_eq!(cases.len(), scenarios.len());
    let zero_divisors = cases.iter().filter(|case| case.expected_error).count();
    assert_eq!(
        zero_divisors,
        rows()
            .iter()
            .filter(|row| matches!(row.outcome, Outcome::Error { .. }))
            .count()
    );
}
