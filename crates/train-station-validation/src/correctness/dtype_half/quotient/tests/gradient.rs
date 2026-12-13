//! Present-zero expectations are independent of the candidate; the candidate pin observes them.

#![allow(clippy::print_stdout)]

use super::super::super::equality::{encoding, number};
use super::super::super::fmod::{Cotangent, matches_cotangent, seed_fixture};
use super::super::{GradientScenario, existing_gradient, gradient_scenarios};
use crate::fixture::FixtureDtype;
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn same_state(expected: Option<&Cotangent>, actual: Option<(&str, &EncodedTensor)>) -> bool {
    match (expected, actual) {
        (Some(expected), Some((dtype, actual))) => matches_cotangent(expected, dtype, actual),
        (None, None) => true,
        _ => false,
    }
}

#[test]
fn div_trunc_gradient_expectations_cover_each_dtype_shape_seed_and_scalar_branch() {
    let rows = gradient_scenarios();
    let mut counts = [0usize; 4];
    let mut cotangents = 0;

    for row in &rows {
        let slot = ["f32", "f64", "f16", "bf16"]
            .iter()
            .position(|dtype| *dtype == row.dtype)
            .unwrap();
        counts[slot] += 1;
        assert_eq!(row.vjps.len(), 2);

        for vjp in &row.vjps {
            assert_eq!(vjp.seed.shape(), row.expected.shape());
            for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
                let Some(cotangent) = cotangent else { continue };
                assert_eq!(cotangent.dtype, row.fixture.bases()[slot].dtype());
                assert_eq!(
                    cotangent.expected.shape(),
                    row.fixture.tensors()[slot]
                        .shape()
                        .iter()
                        .map(|&dim| dim as u64)
                        .collect::<Vec<_>>()
                );
                assert!(cotangent.expected.bytes().iter().all(|&byte| byte == 0));
                assert_eq!(cotangent.native.as_ref(), Some(&cotangent.expected));
                cotangents += 1;
            }
        }
    }

    for dtype in ["f32", "f64", "f16", "bf16"] {
        let rows: Vec<_> = rows.iter().filter(|row| row.dtype == dtype).collect();
        assert!(
            rows.iter().any(|row| row.expected.shape().is_empty()),
            "{dtype} scalar"
        );
        assert!(
            rows.iter().any(|row| row.expected.bytes().is_empty()),
            "{dtype} empty"
        );
        assert!(
            rows.iter()
                .any(|row| row.fixture.tensors()[0].shape() != row.fixture.tensors()[1].shape()),
            "{dtype} broadcast"
        );
    }

    for half in ["f16", "bf16"] {
        assert!(
            rows.iter().any(|row| row.dtype == half
                && row.fixture.tensors()[1].shape().is_empty()
                && matches!(row.fixture.bases()[1].dtype(), "f32" | "f64")),
            "{half} original floating scalar divisor"
        );
    }

    println!(
        "div_trunc_gradient expectations rows={} per_dtype={counts:?} cotangents={cotangents}",
        rows.len()
    );
    assert_eq!(counts, [44, 46, 170, 170]);
    assert_eq!(cotangents, 1288);
}

/// No byte matcher may conflate an absent edge, a negative zero, or `seed * 0` with an explicitly
/// present positive zero. Empty tensors still distinguish presence, shape, dtype and length.
#[test]
fn div_trunc_gradient_state_checker_rejects_absence_structure_sign_and_seed_times_zero() {
    let mut faults = [0usize; 6];

    for row in gradient_scenarios() {
        for vjp in &row.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                let expected = &cotangent.expected;
                let shape = expected.shape().to_vec();
                let width = FixtureDtype::named(cotangent.dtype).unwrap().width;

                assert!(same_state(
                    Some(cotangent),
                    Some((cotangent.dtype, expected))
                ));
                assert!(!same_state(None, Some((cotangent.dtype, expected))));
                assert!(!same_state(Some(cotangent), None));
                faults[0] += 1;

                assert!(!same_state(Some(cotangent), Some(("i64", expected))));
                faults[1] += 1;

                let mut wrong_shape = shape.clone();
                wrong_shape.push(1);
                let wrong_shape = EncodedTensor::new(wrong_shape, expected.bytes().to_vec());
                assert!(!same_state(
                    Some(cotangent),
                    Some((cotangent.dtype, &wrong_shape))
                ));
                faults[2] += 1;

                let mut extra = expected.bytes().to_vec();
                extra.extend(vec![0; width]);
                let extra = EncodedTensor::new(shape.clone(), extra);
                assert!(!same_state(
                    Some(cotangent),
                    Some((cotangent.dtype, &extra))
                ));
                faults[3] += 1;
                if expected.bytes().is_empty() {
                    continue;
                }

                let negative: Vec<_> = expected
                    .bytes()
                    .chunks_exact(width)
                    .flat_map(|_| encoding(cotangent.dtype, -0.0))
                    .collect();
                let negative = EncodedTensor::new(shape.clone(), negative);
                assert!(!same_state(
                    Some(cotangent),
                    Some((cotangent.dtype, &negative))
                ));
                faults[4] += 1;

                let seed_width = FixtureDtype::named(row.dtype).unwrap().width;
                let seeds: Vec<_> = vjp
                    .seed
                    .bytes()
                    .chunks_exact(seed_width)
                    .map(|bytes| number(row.dtype, bytes))
                    .collect();

                if seeds.is_empty() {
                    continue;
                }

                let bytes: Vec<_> = (0..expected.bytes().len() / width)
                    .flat_map(|index| encoding(cotangent.dtype, seeds[index % seeds.len()] * 0.0))
                    .collect();
                let faulty = EncodedTensor::new(shape, bytes);
                faults[5] += usize::from(!same_state(
                    Some(cotangent),
                    Some((cotangent.dtype, &faulty)),
                ));
            }
        }
    }

    println!("div_trunc_gradient rejected state faults={faults:?}");
    assert_eq!(faults, [1288, 1288, 1288, 1288, 1248, 836]);
}

fn encoded(tensor: &train_station::Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&dim| dim as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn pin(row: &GradientScenario, tracked: u8, populated: bool) -> usize {
    let inputs: Vec<_> = row
        .fixture
        .import()
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(slot, input)| input.requires_grad(tracked & (1 << slot) != 0).unwrap())
        .collect();
    let before: Vec<_> = inputs.iter().map(encoded).collect();
    let expected = &row.vjps[0];
    let existing: Vec<_> = [&expected.dividend, &expected.divisor]
        .into_iter()
        .map(|cotangent| cotangent.as_ref().map(existing_gradient))
        .collect();

    if populated {
        for (slot, input) in inputs
            .iter()
            .enumerate()
            .filter(|(slot, _)| tracked & (1 << slot) != 0)
        {
            let cotangent = [&expected.dividend, &expected.divisor][slot]
                .as_ref()
                .unwrap();
            let seed = seed_fixture(existing[slot].as_ref().unwrap(), cotangent.dtype)
                .import()
                .unwrap()
                .remove(0);
            input
                .backward_with(train_station::BackwardOptions::new().with_seed(seed))
                .unwrap();
        }
    }

    for vjp in &row.vjps {
        let output = inputs[0].div_trunc(&inputs[1]).unwrap();
        let actual = encoded(&output);

        let forward = if matches!(row.dtype, "f16" | "bf16") {
            super::super::matches(&row.expected, row.dtype, output.dtype().name(), &actual)
        } else {
            super::super::div_floor::matches(
                &row.expected,
                (row.dtype, output.dtype().name()),
                &actual,
            )
        };
        assert!(forward, "{} candidate forward", row.name);

        let seed = vjp.seed_fixture(row.dtype).import().unwrap().remove(0);
        let outcome = output.backward_with(train_station::BackwardOptions::new().with_seed(seed));

        if tracked == 0 {
            let error = outcome.expect_err("an untracked output has no gradient edge");
            assert_eq!(
                error.kind(),
                train_station::ErrorKind::Gradient,
                "{}",
                row.name
            );
            assert!(
                error
                    .to_string()
                    .contains("backward requires a tracked tensor"),
                "{}: {error}",
                row.name
            );
        } else {
            outcome.unwrap_or_else(|error| panic!("{} backward: {error}", row.name));
        }

        for (slot, input) in inputs.iter().enumerate() {
            assert_eq!(
                encoded(input),
                before[slot],
                "{} source unchanged",
                row.name
            );

            let cotangent = [&vjp.dividend, &vjp.divisor][slot].as_ref();
            if tracked & (1 << slot) == 0 {
                assert!(input.grad().is_none(), "{} absent slot {slot}", row.name);
                continue;
            }

            let gradient = input.grad().unwrap();
            let state = encoded(&gradient);
            let cotangent = cotangent.unwrap();

            if populated {
                // A positive-zero adjoint added to a finite value preserves its exact bits.
                assert_eq!(gradient.dtype().name(), cotangent.dtype, "{}", row.name);
                assert_eq!(&state, existing[slot].as_ref().unwrap(), "{}", row.name);
            } else {
                assert!(
                    same_state(Some(cotangent), Some((gradient.dtype().name(), &state))),
                    "{} present zero slot {slot}",
                    row.name
                );
            }
        }
    }

    row.vjps.len()
}

#[test]
fn div_trunc_gradient_candidate_gives_present_zeros_and_accumulates_onto_existing_gradients() {
    let mut observations = 0;

    for row in gradient_scenarios() {
        for tracked in (0..=3).filter(|tracked| tracked & !row.gradient_slots() == 0) {
            for populated in [false, true] {
                observations += pin(&row, tracked, populated);
            }
        }
    }

    println!("div_trunc_gradient candidate observations={observations}");
    assert_eq!(observations, 5152);
}
