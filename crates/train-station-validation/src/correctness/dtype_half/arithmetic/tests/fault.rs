//! The independent `add`/`sub`/`mul`/`div` oracles reject their faults: every fault family changes
//! the expectation of at least one fixture, and the honest recomputation changes none.

#![allow(clippy::print_stdout)]

use super::super::super::encode;
use super::super::{
    Arithmetic, Data, Rounding, Scenario, Spec, decode, half_values, is_float, is_single, matches,
    matches_cotangent, reduced, scenarios, specs, stored_cotangent,
};
use crate::worker::EncodedTensor;

fn expected(row: &Scenario) -> &EncodedTensor {
    row.expected.as_ref().unwrap()
}

/// The `operation` forward over every row that `fault` recomputes, counting the rows whose
/// expectation the faulty recomputation changes.
fn rejected_forward(
    operation: Arithmetic,
    fault: impl Fn(&Data, &Spec, &Scenario) -> EncodedTensor,
) -> usize {
    let all = specs();
    scenarios(operation)
        .iter()
        .zip(&all)
        .filter(|(row, _)| row.expected.is_some())
        .filter(|(row, spec)| {
            let faulty = fault(&Data::new(spec, false), spec, row);

            !matches(expected(row), row.half, row.half, &faulty)
        })
        .count()
}

#[test]
fn half_arithmetic_forward_oracle_faults_are_rejected() {
    let original = |operation: Arithmetic, row: &Scenario| {
        row.rounding == Rounding::SingleElement && operation.reads_original()
    };
    for operation in Arithmetic::ALL {
        // The honest recomputation reproduces every fixture.
        assert_eq!(
            rejected_forward(operation, |data, _, row| data
                .forward(operation, original(operation, row))),
            0,
            "{operation:?}"
        );
        // The first-operand-to-second-operand swap changes the non-commutative operations.
        let swapped = rejected_forward(operation, |data, _, row| {
            let brain = data.half == "bf16";
            let mut bytes = Vec::new();
            for &(first, second) in &data.positions {
                let result = operation.apply(
                    data.sides[1].value(second, false),
                    data.sides[0].value(first, false),
                );
                bytes.extend(super::super::narrow(result, brain).to_le_bytes());
            }

            EncodedTensor::new(expected_shape(row), bytes)
        });
        // A class mistake: reading the converted (or the original) second operand instead.
        let wrong_class = rejected_forward(operation, |data, _, row| {
            data.forward(operation, !original(operation, row))
        });
        // An integer wrapped to 16 bits before it converts.
        let wrapped = rejected_forward(operation, |_, spec, row| {
            let mut data = Data::new(spec, false);
            for (side, operand) in data.sides.iter_mut().zip([&spec.left, &spec.right]) {
                if !is_float(operand.dtype) {
                    for value in &mut side.converted {
                        *value = decode(encode(f64::from(*value as i128 as i16), false), false);
                    }
                }
            }

            data.forward(operation, original(operation, row))
        });
        println!(
            "half_{} forward faults rejected by fixtures: swapped={swapped} class={wrong_class} wrapped={wrapped}",
            operation.name()
        );
        assert!(wrong_class > 0 && wrapped > 0, "{operation:?}");

        match operation {
            Arithmetic::Add => assert_eq!(swapped, 0),
            Arithmetic::Sub | Arithmetic::Div => assert!(swapped > 0),
            Arithmetic::Mul => {}
        }
    }
}

fn expected_shape(row: &Scenario) -> Vec<u64> {
    expected(row).shape().to_vec()
}

/// Gradients of the rows with a VJP, with `fault` instead of the honest contributions, counting
/// the rows whose first-seed gradient changes.
fn rejected_gradient(
    operation: Arithmetic,
    fault: impl Fn(&Data, &[f64], [bool; 2]) -> [Vec<f64>; 2],
) -> usize {
    let all = specs();
    scenarios(operation)
        .iter()
        .zip(&all)
        .filter(|(row, _)| !row.vjps.is_empty())
        .filter(|(row, spec)| {
            let data = Data::new(spec, false);
            let vjp = &row.vjps[0];
            let seed = half_values(row.half, &vjp.seed);
            let single = [is_single(&spec.left), is_single(&spec.right)];
            let parts = fault(&data, &seed, single);

            [(&vjp.first, &spec.left), (&vjp.second, &spec.right)]
                .into_iter()
                .enumerate()
                .any(|(slot, (cotangent, operand))| {
                    cotangent.as_ref().is_some_and(|honest| {
                        let faulty = stored_cotangent(
                            &spec.fixture,
                            slot,
                            reduced(row.half, operand, slot, (&data.shapes, &parts[slot])),
                        );

                        !matches_cotangent(honest, honest.dtype, &faulty)
                    })
                })
        })
        .count()
}

#[test]
fn half_arithmetic_gradient_oracle_faults_are_rejected() {
    for operation in Arithmetic::ALL {
        let honest =
            |data: &Data, seed: &[f64], single| data.contributions(operation, seed, single);
        assert_eq!(rejected_gradient(operation, honest), 0, "{operation:?}");
        let swapped_slots = rejected_gradient(operation, |data, seed, single| {
            let [first, second] = honest(data, seed, single);
            [second, first]
        });
        let missing_negation = rejected_gradient(operation, |data, seed, single| {
            let [first, second] = honest(data, seed, single);
            [first, second.iter().map(|value| -value).collect()]
        });
        let converted_operand = rejected_gradient(operation, |data, seed, _| {
            honest(data, seed, [false, false])
        });
        let seed_only = rejected_gradient(operation, |data, seed, single| {
            let [_, second] = honest(data, seed, single);
            [seed.to_vec(), second]
        });
        println!(
            "half_{} gradient faults rejected by fixtures: swapped={swapped_slots} negation={missing_negation} class={converted_operand} seed_only={seed_only}",
            operation.name()
        );

        match operation {
            Arithmetic::Add => {
                assert_eq!((swapped_slots, converted_operand, seed_only), (0, 0, 0));
                assert!(missing_negation > 0);
            }
            Arithmetic::Sub => {
                assert_eq!((converted_operand, seed_only), (0, 0));
                assert!(swapped_slots > 0 && missing_negation > 0);
            }
            Arithmetic::Mul | Arithmetic::Div => {
                assert!(swapped_slots > 0 && missing_negation > 0 && converted_operand > 0);
                assert!(seed_only > 0);
            }
        }
    }
}
