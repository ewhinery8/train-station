//! The candidate pins: every row produces its result dtype equal to the independent expectation
//! with and without gradient requests, in-place and operator forms follow the same rule, native
//! relations are counted per class and the matcher is fault-checked.

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::super::super::equality::{Operand, encoding, number, pair_fixture};
use super::super::super::fmod::gradient_slots;
use super::{
    Candidate, ErrorKind, Native, Pin, candidate_state, in_place_state, matches, pinned, pins,
    promoted_pins,
};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn tracked_masks(slots: u8) -> impl Iterator<Item = u8> {
    (0..=3).filter(move |tracked| tracked & !slots == 0)
}

fn encoded(tensor: &train_station::Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&dim| dim as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_candidate_state_matches_the_pin_for_every_row() {
    let rows = pins();
    let names: HashSet<_> = rows.iter().map(|row| row.name.as_str()).collect();
    assert_eq!(names.len(), rows.len());
    let halves = rows.iter().filter(|row| row.is_half_result()).count();
    assert_eq!((halves, rows.len() - halves), (392, PROMOTED));

    let mut observations = 0;
    for row in &rows {
        assert_eq!(row.candidate, pinned(row.result), "{}", row.name);
        for tracked in tracked_masks(gradient_slots(&row.fixture)) {
            assert_eq!(
                candidate_state(&row.fixture, tracked),
                row.candidate,
                "{} tracked={tracked}",
                row.name
            );
            observations += 1;
        }
    }

    println!(
        "half remainder candidate pins half-result={halves} promoted={} observations={observations}",
        rows.len() - halves
    );
    assert_eq!(observations, OBSERVATIONS);
}

/// Promoted rows: 2 halves x 3 other dtypes x 2 orders x (7 layouts and one broadcast pair),
/// less the layouts whose result stays a half (a rank-zero wider float beside a dimensioned
/// half).
const PROMOTED: usize = 56;

/// Every pinned row: the 392 half-result rows and the promoted ones.
const ROWS: usize = 392 + PROMOTED;

const OBSERVATIONS: usize = 1336;

fn tracked_inputs(row: &Pin, tracked: u8) -> Vec<train_station::Tensor> {
    row.fixture
        .import()
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(slot, input)| input.requires_grad(tracked & (1 << slot) != 0).unwrap())
        .collect()
}

/// A populated gradient in `input`'s own dtype and shape, as a leaf backward with a nonuniform
/// seed leaves it.
fn populate(input: &train_station::Tensor) {
    let shape: Vec<usize> = input.shape().to_vec();
    let dtype = ["f16", "bf16", "f32", "f64"]
        .into_iter()
        .find(|&name| name == input.dtype().name())
        .unwrap();
    let seed = Operand::new(dtype, &shape, &[0.5, -1.5, 2.0]);
    let seed = pair_fixture(&seed, &seed).import().unwrap().remove(0);
    input
        .backward_with(train_station::BackwardOptions::new().with_seed(seed))
        .unwrap();
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_native_relations_name_every_exception() {
    let rows = pins();
    let count = |native: Native| rows.iter().filter(|row| row.native == native).count();
    let counts = [
        count(Native::Equal),
        count(Native::QuotientOverflow),
        count(Native::WideInteger),
    ];
    println!("half remainder native relations equal,quotient-overflow,wide={counts:?}");
    assert_eq!(counts, NATIVE_RELATIONS);

    for row in rows.iter().filter(|row| row.native == Native::WideInteger) {
        assert!(row.name.contains("128"), "{}", row.name);
        assert!(row.is_half_result(), "{}", row.name);
    }

    // The vector-lane defect needs an F32 quotient that overflows: a half result only from BF16
    // values, which reach 3e38, and an F32 result from any pair with an F32 or BF16 dividend.
    for row in rows
        .iter()
        .filter(|row| row.native == Native::QuotientOverflow)
    {
        if row.is_half_result() {
            assert_eq!(row.result, "bf16", "{}", row.name);
        } else {
            assert_eq!(row.result, "f32", "{}", row.name);
        }
    }
}

const NATIVE_RELATIONS: [usize; 3] = [390, 22, 36];

#[test]
fn half_remainder_pin_check_rejects_a_refused_or_differently_typed_state() {
    for row in [
        pins().into_iter().find(Pin::is_half_result).unwrap(),
        promoted_pins().remove(0),
    ] {
        let state = candidate_state(&row.fixture, 0);
        assert_eq!(state, row.candidate);
        let other = if row.result == "f32" { "f64" } else { "f32" };
        let narrower = if row.result == "f16" { "bf16" } else { "f16" };
        for plant in [
            Candidate::Produced(other.to_string()),
            Candidate::Produced(narrower.to_string()),
            Candidate::Refused(ErrorKind::Dtype),
            Candidate::Refused(ErrorKind::Shape),
        ] {
            assert_ne!(state, plant);
        }
    }
}

/// The in-place rule: a snapshot update keeps the dividend's dtype and shape. A real float
/// dividend takes ATen's `canCast`: the remainder is computed in the result dtype and rounds once
/// into the dividend's, so it succeeds whenever the result has the dividend's shape (the shape is
/// reported first, the dtype never refuses a real float to a real float). Any other dividend
/// keeps the stricter rule: the result must also have the dividend's dtype.
fn expected_in_place(row: &Pin) -> Candidate {
    let dividend = &row.fixture.bases()[0];
    let is_real_float_target = matches!(dividend.dtype(), "f16" | "bf16" | "f32" | "f64");
    let result_shape: Vec<usize> = row
        .expected
        .shape()
        .iter()
        .map(|&dim| dim as usize)
        .collect();

    // The dividend's view shape (a sliced or transposed operand differs from its base). ATen
    // reports an expanding target before the cast, so the shape comes first.
    let view = row.fixture.import().unwrap().remove(0);
    if view.shape() != result_shape {
        return Candidate::Refused(ErrorKind::Shape);
    }
    if !is_real_float_target && dividend.dtype() != row.result {
        return Candidate::Refused(ErrorKind::Dtype);
    }

    Candidate::Produced(dividend.dtype().to_string())
}

/// The row's expectation after an in-place update: the independent result element rounded once
/// into the dividend's dtype (the identity when the result already has that dtype).
fn in_place_pin(row: &Pin, dtype: &str) -> Pin {
    if row.result == dtype {
        return row.clone();
    }

    let dtype = match dtype {
        "f16" => "f16",
        "bf16" => "bf16",
        "f32" => "f32",
        "f64" => "f64",
        other => unreachable!("an in-place real float row has no dtype {other}"),
    };
    let source_width = encoding(row.result, 0.0).len();
    let bytes: Vec<u8> = row
        .expected
        .bytes()
        .chunks_exact(source_width)
        .flat_map(|element| encoding(dtype, number(row.result, element)))
        .collect();

    Pin {
        result: dtype,
        expected: EncodedTensor::new(row.expected.shape().to_vec(), bytes),
        ..row.clone()
    }
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_in_place_follows_the_dtype_and_shape_rule() {
    let mut produced = 0;
    for row in pins() {
        let state = in_place_state(&row.fixture);
        assert_eq!(state, expected_in_place(&row), "{}", row.name);

        let dividend_dtype = row.fixture.bases()[0].dtype();
        let mut inputs = row.fixture.import().unwrap();
        let divisor = inputs.pop().unwrap();
        let mut dividend = inputs.remove(0);
        let before = encoded(&dividend);
        let outcome = dividend.remainder_(&divisor);

        match state {
            Candidate::Refused(kind) => {
                assert_eq!(outcome.unwrap_err().kind(), kind, "{}", row.name);
                assert_eq!(encoded(&dividend), before, "{} unchanged", row.name);
            }
            Candidate::Produced(_) => {
                outcome.unwrap();
                assert!(
                    matches(
                        &in_place_pin(&row, dividend_dtype),
                        dividend.dtype().name(),
                        &encoded(&dividend)
                    ),
                    "{} in place",
                    row.name
                );
                produced += 1;
            }
        }
    }

    println!("half remainder in-place produced={produced}");
    assert_eq!(produced, IN_PLACE_PRODUCED);
}

/// 282 rows: 236 base rows, 18 real float dividends whose result dtype is wider than their own (a
/// real float target rounds a wider result once) and 28 extent rows of the same-shape pairs.
const IN_PLACE_PRODUCED: usize = 282;

/// The operator forms follow the method: `%` equals the independent expectation for every row and
/// `%=` leaves the target unchanged when the in-place rule refuses it.
#[test]
fn half_remainder_operator_forms_follow_the_method() {
    let mut checked = 0;
    for row in pins() {
        let inputs = row.fixture.import().unwrap();
        let output = &inputs[0] % &inputs[1];

        assert!(
            matches(&row, output.dtype().name(), &encoded(&output)),
            "{} operator",
            row.name
        );
        let owned = &inputs[0].clone() % inputs[1].clone();
        assert_eq!(encoded(&owned), encoded(&output), "{} owned", row.name);

        if matches!(expected_in_place(&row), Candidate::Refused(_)) {
            let mut target = row.fixture.import().unwrap().remove(0);
            let before = encoded(&target);
            let panic = catch_unwind(AssertUnwindSafe(|| target %= &inputs[1]));
            assert!(panic.is_err(), "{} assign operator", row.name);
            assert_eq!(encoded(&target), before, "{} assign unchanged", row.name);
        }
        checked += 1;
    }

    assert_eq!(checked, ROWS);
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_forward_equals_the_independent_expectation() {
    let mut checked = 0;
    for row in &pins() {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs.iter().map(encoded).collect();
        let output = inputs[0].remainder(&inputs[1]).unwrap();
        let actual = encoded(&output);
        assert!(matches(row, output.dtype().name(), &actual), "{}", row.name);

        for (input, bytes) in inputs.iter().zip(&before) {
            assert_eq!(&encoded(input), bytes, "{} operand", row.name);
        }

        // Checker sensitivity: a one-bit change of every element is rejected unless every
        // expected element is NaN, and a wrong dtype or an extra element always is.
        let width = encoding(row.result, 0.0).len();
        let all_nan = row
            .expected
            .bytes()
            .chunks_exact(width)
            .all(|element| number(row.result, element).is_nan());
        let mut flipped = actual.bytes().to_vec();
        flipped
            .iter_mut()
            .step_by(width)
            .for_each(|byte| *byte ^= 1);
        let flipped = EncodedTensor::new(actual.shape().to_vec(), flipped);
        assert_eq!(matches(row, row.result, &flipped), all_nan, "{}", row.name);
        let wrong = if row.result == "f32" { "f64" } else { "f32" };
        assert!(!matches(row, wrong, &actual), "{}", row.name);
        let mut longer = actual.bytes().to_vec();
        longer.extend(std::iter::repeat_n(0, width));
        let longer = EncodedTensor::new(vec![(longer.len() / width) as u64], longer);
        assert!(!matches(row, row.result, &longer), "{}", row.name);
        let reshaped = EncodedTensor::new(
            vec![actual.bytes().len() as u64 / width as u64 + 1],
            actual.bytes().to_vec(),
        );
        assert!(!matches(row, row.result, &reshaped), "{}", row.name);
        checked += 1;
    }

    println!("half remainder forward rows={checked}");
    assert_eq!(checked, ROWS);
}

/// One seeded backward of a row with every floating operand tracked, over fresh and populated
/// leaves: each gradient exists in its operand's own dtype and shape. Gradient values of a
/// row are not pinned here: the candidate gradient tests of the gradient expectations check the
/// values of the same-half rows and of the mixed rows (the derivative over the original operands).
#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_backward_keeps_each_operands_dtype_and_shape() {
    let mut checked = 0;
    for (row, populated) in pins().iter().flat_map(|row| [(row, false), (row, true)]) {
        let tracked = gradient_slots(&row.fixture);
        let inputs = tracked_inputs(row, tracked);

        if populated {
            inputs
                .iter()
                .enumerate()
                .filter(|(slot, _)| tracked & (1 << slot) != 0)
                .for_each(|(_, input)| populate(input));
        }

        let output = inputs[0].remainder(&inputs[1]).unwrap();
        let shape: Vec<usize> = row
            .expected
            .shape()
            .iter()
            .map(|&dim| dim as usize)
            .collect();
        let seed = Operand::new(row.result, &shape, &[1.5, -0.5, 2.0, -2.5, 0.25]);
        let seed = pair_fixture(&seed, &seed).import().unwrap().remove(0);

        output
            .backward_with(train_station::BackwardOptions::new().with_seed(seed))
            .unwrap_or_else(|error| panic!("{} backward: {error}", row.name));

        for (slot, input) in inputs.iter().enumerate() {
            if tracked & (1 << slot) == 0 {
                assert!(input.grad().is_none(), "{} slot {slot}", row.name);
                continue;
            }
            let gradient = input
                .grad()
                .unwrap_or_else(|| panic!("{} slot {slot}", row.name));
            assert_eq!(gradient.dtype(), input.dtype(), "{} slot {slot}", row.name);
            assert_eq!(gradient.shape(), input.shape(), "{} slot {slot}", row.name);
        }
        checked += 1;
    }

    println!("half remainder backward runs={checked}");
    assert_eq!(checked, 2 * ROWS);
}
