//! The candidate pins: every row produces its pinned result dtype, with and without gradient
//! requests; native relations are counted per class; the
//! independent accumulation expectation and the matchers are fault-checked.

use std::collections::HashSet;

use super::super::super::equality::{encoding, number};
use super::super::super::fmod::gradient_slots;
use super::super::super::quotient::existing_gradient;
use super::{Candidate, ErrorKind, Native, accumulated, candidate_state, pinned, pins};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn tracked_masks(slots: u8) -> impl Iterator<Item = u8> {
    (0..=3).filter(move |tracked| tracked & !slots == 0)
}

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_candidate_produces_the_pinned_dtype_for_every_row() {
    let rows = pins();
    assert_eq!(rows.len(), 404);
    let names: HashSet<_> = rows.iter().map(|row| row.name.as_str()).collect();
    assert_eq!(names.len(), rows.len());
    let mut observations = 0;

    for row in &rows {
        assert_eq!(row.candidate, pinned(row.result), "{}", row.name);
        assert_eq!(
            row.candidate,
            Candidate::Produced(row.result.to_string()),
            "{}",
            row.name
        );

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
        "half div_floor candidate pins rows={} observations={observations}",
        rows.len()
    );
    assert_eq!(observations, OBSERVATIONS);
}

const OBSERVATIONS: usize = 1184;

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_native_relations_name_every_exception() {
    let rows = pins();
    let count = |native: Native| rows.iter().filter(|row| row.native == native).count();
    let counts = [
        count(Native::Equal),
        count(Native::DoubleRounding),
        count(Native::WideInteger),
        count(Native::Materialized),
    ];

    println!("half div_floor native relations equal,double-rounding,wide,materialized={counts:?}");
    assert_eq!(counts, [360, 2, 36, 6]);

    for row in rows
        .iter()
        .filter(|row| row.native == Native::DoubleRounding)
    {
        println!("half div_floor double-rounding row {}", row.name);
        assert!(
            row.name.contains("_i64_") || row.name.contains("_u64_"),
            "{}",
            row.name
        );
    }
    for row in rows.iter().filter(|row| row.native == Native::WideInteger) {
        assert!(row.name.contains("128"), "{}", row.name);
    }
}

#[test]
fn half_div_floor_pin_check_rejects_a_produced_or_differently_refused_state() {
    let row = &pins()[0];
    let state = candidate_state(&row.fixture, 0);
    assert_eq!(state, row.candidate);

    // Plants: a produced other dtype and another error kind each differ.
    for plant in [
        Candidate::Produced("f64".to_string()),
        Candidate::Produced("f32".to_string()),
        Candidate::Refused(ErrorKind::Shape),
        Candidate::Refused(ErrorKind::Execution),
    ] {
        assert_ne!(state, plant);
    }
}

fn bits(tensor: &EncodedTensor) -> Vec<u8> {
    tensor.bytes().to_vec()
}

#[test]
fn half_div_floor_accumulation_adds_a_positive_zero_to_each_existing_value() {
    for dtype in ["f16", "bf16", "f32", "f64"] {
        let width = encoding(dtype, 0.0).len();
        let values = [
            0.25,
            -1.5,
            3.0,
            2.0,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];

        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&value| encoding(dtype, value))
            .collect();
        let existing = EncodedTensor::new(vec![values.len() as u64], bytes);
        let after = accumulated(&existing, dtype);
        assert_eq!(after.shape(), existing.shape());

        for (index, (before, after)) in existing
            .bytes()
            .chunks_exact(width)
            .zip(after.bytes().chunks_exact(width))
            .enumerate()
        {
            let (old, new) = (number(dtype, before), number(dtype, after));
            if old.is_nan() {
                assert!(new.is_nan(), "{dtype} {index}");
            } else if old == 0.0 {
                // A negative zero plus a positive zero is a positive zero.
                assert_eq!(new.to_bits(), 0.0f64.to_bits(), "{dtype} {index}");
            } else {
                assert_eq!(before, after, "{dtype} {index} keeps its bits");
            }
        }

        // The identity is a fault: it leaves the negative zero negative.
        assert_ne!(bits(&accumulated(&existing, dtype)), bits(&existing));
    }
}

#[test]
fn half_div_floor_accumulation_keeps_the_finite_existing_gradient_the_candidate_pins() {
    // The shared nonuniform finite existing gradient is unchanged by a positive-zero adjoint, as
    // the truncating quotient's candidate pin observes for every requested slot.
    let mut checked = 0;

    for row in super::super::gradient::gradient_scenarios() {
        for vjp in row.vjps() {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                let existing = existing_gradient(cotangent);
                assert_eq!(
                    accumulated(&existing, cotangent.dtype),
                    existing,
                    "{}",
                    row.name()
                );
                checked += 1;
            }
        }
    }

    assert_eq!(checked, 960);
}

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_candidate_forward_equals_the_independent_expectation_for_every_row() {
    let mut checked = 0;

    for row in pins() {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let output = inputs[0].div_floor(&inputs[1]).unwrap();
        let actual = EncodedTensor::new(
            output.shape().iter().map(|&dim| dim as u64).collect(),
            encode_tensor_bytes(&output).unwrap(),
        );

        assert!(
            super::super::matches(&row.expected, row.result, output.dtype().name(), &actual),
            "{}",
            row.name
        );

        for (input, bytes) in inputs.iter().zip(before) {
            assert_eq!(encode_tensor_bytes(input).unwrap(), bytes, "{}", row.name);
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

        assert_eq!(
            super::super::matches(&row.expected, row.result, row.result, &flipped),
            all_nan,
            "{} flipped bits",
            row.name
        );

        let wrong = if row.result == "f32" { "f64" } else { "f32" };
        assert!(!super::super::matches(
            &row.expected,
            row.result,
            wrong,
            &actual
        ));

        let mut longer = actual.bytes().to_vec();
        longer.extend(std::iter::repeat_n(0, width));
        let longer = EncodedTensor::new(vec![(longer.len() / width) as u64], longer);
        assert!(!super::super::matches(
            &row.expected,
            row.result,
            row.result,
            &longer
        ));

        checked += 1;
    }

    println!("half div_floor candidate forward rows={checked}");
    assert_eq!(checked, 404);
}
