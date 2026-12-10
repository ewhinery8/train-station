//! The half `div_floor` gradient expectations: state, dtype and shape accounting per operand,
//! agreement with the truncating quotient's independent states, and fault sensitivity of the
//! state matcher.

use super::super::super::equality::{encoding, number};
use super::super::super::fmod::{Cotangent, matches_cotangent, seed_fixture};
use super::super::super::quotient::existing_gradient;
use super::gradient_scenarios;
use crate::correctness::half_quotient::{self, GradientScenario};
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

fn cotangents(row: &GradientScenario) -> impl Iterator<Item = (usize, &Cotangent)> {
    row.vjps().iter().flat_map(|vjp| {
        [&vjp.dividend, &vjp.divisor]
            .into_iter()
            .enumerate()
            .filter_map(|(slot, cotangent)| cotangent.as_ref().map(|cotangent| (slot, cotangent)))
    })
}

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_gradient_expectations_cover_each_half_shape_seed_and_operand_dtype() {
    let rows = gradient_scenarios();
    let (mut f16, mut bf16, mut total) = (0, 0, 0);

    for row in &rows {
        assert!(row.name().starts_with("half_div_floor_"), "{}", row.name());
        match row.dtype() {
            "f16" => f16 += 1,
            "bf16" => bf16 += 1,
            dtype => panic!("{} result dtype {dtype}", row.name()),
        }
        assert_eq!(row.vjps().len(), 2, "{} seeds", row.name());

        let names: Vec<_> = row.vjps().iter().map(|vjp| vjp.seed_name).collect();
        assert_eq!(names, ["signed", "special"], "{}", row.name());

        for vjp in row.vjps() {
            assert_eq!(vjp.seed.shape(), row.expected().shape(), "{}", row.name());
            let floating: Vec<_> = (0..2)
                .map(|slot| {
                    matches!(
                        row.fixture().bases()[slot].dtype(),
                        "f16" | "bf16" | "f32" | "f64"
                    )
                })
                .collect();

            assert_eq!(
                vjp.dividend.is_some(),
                floating[0],
                "{} dividend",
                row.name()
            );
            assert_eq!(vjp.divisor.is_some(), floating[1], "{} divisor", row.name());
        }

        for (slot, cotangent) in cotangents(row) {
            assert_eq!(cotangent.dtype, row.fixture().bases()[slot].dtype());
            let shape: Vec<_> = row.fixture().tensors()[slot]
                .shape()
                .iter()
                .map(|&dim| dim as u64)
                .collect();
            assert_eq!(cotangent.expected.shape(), shape, "{}", row.name());
            assert!(cotangent.expected.bytes().iter().all(|&byte| byte == 0));
            assert_eq!(cotangent.native.as_ref(), Some(&cotangent.expected));
            total += 1;
        }
    }

    for half in ["f16", "bf16"] {
        let rows: Vec<_> = rows.iter().filter(|row| row.dtype() == half).collect();
        let shapes = |row: &GradientScenario| {
            [0, 1].map(|slot| row.fixture().tensors()[slot].shape().to_vec())
        };

        assert!(
            rows.iter().any(|row| row.expected().shape().is_empty()),
            "{half} rank zero"
        );
        assert!(
            rows.iter().any(|row| row.expected().bytes().is_empty()),
            "{half} empty"
        );
        assert!(
            rows.iter().any(|row| shapes(row)[0] != shapes(row)[1]),
            "{half} broadcast"
        );
        assert!(
            rows.iter().any(|row| row.name().contains("_large_")),
            "{half} floor-specific rows"
        );

        for wide in ["f32", "f64"] {
            assert!(
                rows.iter().any(
                    |row| shapes(row)[1].is_empty() && row.fixture().bases()[1].dtype() == wide
                ),
                "{half} original {wide} scalar divisor"
            );
        }

        for integer in ["i8", "i64", "bool"] {
            assert!(
                rows.iter()
                    .any(|row| (0..2).any(|slot| row.fixture().bases()[slot].dtype() == integer)),
                "{half} {integer} operand"
            );
        }
    }

    println!(
        "half_div_floor_gradient expectations rows={} f16={f16} bf16={bf16} cotangents={total}",
        rows.len()
    );
    assert_eq!((rows.len(), f16, bf16, total), (348, 174, 174, 960));
}

/// The present-zero states do not depend on the forward rounding, so every row must carry the
/// state of the same fixture under truncating division.
#[test]
fn half_div_floor_gradient_states_equal_the_truncating_quotient_states() {
    let truncating = half_quotient::gradient_scenarios();
    let mut shared = 0;

    for row in gradient_scenarios() {
        let name = row.name().replacen("half_div_floor_", "half_quotient_", 1);
        let Some(other) = truncating.iter().find(|other| other.name() == name) else {
            assert!(
                row.name().contains("_large_"),
                "{} has no truncating row",
                row.name()
            );
            continue;
        };

        assert_eq!(
            row.gradient_slots(),
            other.gradient_slots(),
            "{}",
            row.name()
        );

        for (vjp, other) in row.vjps().iter().zip(other.vjps()) {
            assert_eq!(vjp.seed, other.seed, "{}", row.name());
            for (ours, theirs) in [
                (&vjp.dividend, &other.dividend),
                (&vjp.divisor, &other.divisor),
            ] {
                let (ours, theirs) = (ours.as_ref(), theirs.as_ref());
                assert_eq!(
                    ours.map(|c| (c.dtype, &c.expected)),
                    theirs.map(|c| (c.dtype, &c.expected))
                );
            }
        }

        shared += 1;
    }

    assert!(shared > 0);
}

/// No byte matcher may conflate an absent edge, a negative zero, or `seed * 0` with an explicitly
/// present positive zero. Empty tensors still distinguish presence, shape, dtype and length.
#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_gradient_state_checker_rejects_absence_structure_sign_and_seed_times_zero() {
    let mut faults = [0usize; 6];

    for row in gradient_scenarios() {
        for vjp in row.vjps() {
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

                let seed_width = FixtureDtype::named(row.dtype()).unwrap().width;
                let seeds: Vec<_> = vjp
                    .seed
                    .bytes()
                    .chunks_exact(seed_width)
                    .map(|bytes| number(row.dtype(), bytes))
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

    println!("half_div_floor_gradient rejected state faults={faults:?}");
    assert_eq!(faults, [960, 960, 960, 960, 932, 568]);
}

fn encoded(tensor: &train_station::Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&dim| dim as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

/// One seeded backward of a row under `tracked`, returning the observations made: the
/// candidate forward equals the independent expectation, each requested operand holds the
/// expected present zero (or its populated gradient unchanged), and no source changes.
fn observe(row: &GradientScenario, tracked: u8, populated: bool) -> usize {
    let inputs: Vec<_> = row
        .fixture()
        .import()
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(slot, input)| input.requires_grad(tracked & (1 << slot) != 0).unwrap())
        .collect();
    let before: Vec<_> = inputs.iter().map(encoded).collect();
    let first = &row.vjps()[0];
    let slots = [&first.dividend, &first.divisor];
    let existing: Vec<_> = slots
        .iter()
        .map(|cotangent| cotangent.as_ref().map(existing_gradient))
        .collect();
    let requested = |slot: usize| tracked & (1 << slot) != 0;

    if populated {
        for (slot, input) in inputs
            .iter()
            .enumerate()
            .filter(|(slot, _)| requested(*slot))
        {
            let dtype = slots[slot].as_ref().unwrap().dtype;
            let seed = seed_fixture(existing[slot].as_ref().unwrap(), dtype)
                .import()
                .unwrap()
                .remove(0);
            input
                .backward_with(train_station::BackwardOptions::new().with_seed(seed))
                .unwrap();
        }
    }

    for vjp in row.vjps() {
        let output = inputs[0].div_floor(&inputs[1]).unwrap();
        assert!(
            half_quotient::matches(
                row.expected(),
                row.dtype(),
                output.dtype().name(),
                &encoded(&output)
            ),
            "{} candidate forward",
            row.name()
        );

        let seed = vjp.seed_fixture(row.dtype()).import().unwrap().remove(0);
        let outcome = output.backward_with(train_station::BackwardOptions::new().with_seed(seed));

        if tracked == 0 {
            let error = outcome.expect_err("an untracked output has no gradient edge");
            assert_eq!(error.kind(), train_station::ErrorKind::Gradient);
            continue;
        }

        outcome.unwrap_or_else(|error| panic!("{} backward: {error}", row.name()));

        for (slot, input) in inputs.iter().enumerate() {
            assert_eq!(encoded(input), before[slot], "{} source", row.name());
            if !requested(slot) {
                assert!(input.grad().is_none(), "{} absent slot {slot}", row.name());
                continue;
            }

            let gradient = input.grad().unwrap();
            let state = encoded(&gradient);
            let cotangent = [&vjp.dividend, &vjp.divisor][slot].as_ref().unwrap();

            if populated {
                // A positive-zero adjoint added to a finite value keeps its exact bits.
                assert_eq!(gradient.dtype().name(), cotangent.dtype, "{}", row.name());
                assert_eq!(&state, existing[slot].as_ref().unwrap(), "{}", row.name());
            } else {
                assert!(
                    same_state(Some(cotangent), Some((gradient.dtype().name(), &state))),
                    "{} present zero slot {slot}",
                    row.name()
                );
            }
        }
    }

    row.vjps().len()
}

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_candidate_gives_present_zeros_and_accumulates_for_every_row() {
    let (mut rows, mut observations) = (0, 0);

    for row in gradient_scenarios() {
        rows += 1;
        for tracked in (0..=3).filter(|tracked| tracked & !row.gradient_slots() == 0) {
            for populated in [false, true] {
                observations += observe(&row, tracked, populated);
            }
        }
    }

    println!("half_div_floor_gradient candidate rows={rows} observations={observations}");
    assert_eq!((rows, observations), GRADIENT_ROWS);
}

/// Gradient rows (every operand pair of the oracle) and the seeded observations over every mask
/// and accumulation state.
const GRADIENT_ROWS: (usize, usize) = (348, 3840);
