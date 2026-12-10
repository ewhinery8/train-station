pub(super) mod integer_value;

use std::collections::HashSet;

use train_station::BackwardOptions;

use crate::correctness::ternary_typed::{
    FAMILIES, Scenario, additional_ledger_rows, cases, same, same_gradients, scenarios, seed_for,
};
use crate::worker::process::encode_outputs;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, GradSlot, WorkerOutcome};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[test]
fn complex_lerp_native_forms_keep_the_candidate_zero_sign_and_reject_component_faults() {
    for scenario in scenarios("lerp")
        .into_iter()
        .filter(|scenario| scenario.native_lerp_path_conflict())
    {
        let expected = scenario.expected();
        let width = if scenario.dtype == "c64" { 4 } else { 8 };
        let mut vector_bytes = expected.bytes().to_vec();
        vector_bytes[width..2 * width].fill(0);
        let vector = EncodedTensor::new(expected.shape().to_vec(), vector_bytes);

        assert!(scenario.native_output_matches(&expected));
        assert!(scenario.native_output_matches(&vector));
        assert!(!same(scenario.dtype, &vector, &expected));
        assert_eq!(
            scenario.row().kind(),
            crate::correctness::ObligationKind::WorkspaceDivergence
        );

        for component in 0..16 {
            let mut bytes = vector.bytes().to_vec();
            let fault = if width == 4 {
                42.0f32.to_le_bytes().to_vec()
            } else {
                42.0f64.to_le_bytes().to_vec()
            };
            bytes[component * width..(component + 1) * width].copy_from_slice(&fault);
            assert!(!scenario.native_output_matches(&EncodedTensor::new(vec![8], bytes)));
        }

        assert!(
            !scenario
                .native_output_matches(&EncodedTensor::new(vec![4, 2], vector.bytes().to_vec()))
        );
    }
}

#[test]
fn every_original_typed_domain_row_has_its_own_seed_and_all_new_edge_rows_are_unique() {
    let mut original = Vec::new();
    crate::correctness::lerp_ledger::push_rows(&mut original);
    crate::correctness::addcmul_ledger::push_rows(&mut original);
    crate::correctness::addcdiv_ledger::push_rows(&mut original);

    let original: Vec<_> = original
        .iter()
        .filter(|row| row.scenario() == "domain")
        .collect();
    let cases: Vec<_> = FAMILIES.iter().flat_map(|family| cases(family)).collect();

    assert_eq!(original.len(), 35);
    assert_eq!(cases.len(), 195);
    assert_eq!(additional_ledger_rows().len(), 160);

    let names: HashSet<_> = cases.iter().map(|case| case.case_id.as_str()).collect();
    assert_eq!(names.len(), 195);
    let ids: HashSet<_> = cases
        .iter()
        .flat_map(|case| case.obligation_ids.iter())
        .collect();
    assert_eq!(ids.len(), 195);

    for row in original {
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.obligation_ids.iter().any(|id| id == row.id()))
                .count(),
            1,
            "{}",
            row.id()
        );
    }

    for case in cases {
        assert_eq!(seed_for(&case).is_some(), case.derivative_order == 1);
    }
}

fn candidate(scenario: Scenario) -> (Vec<train_station::Tensor>, Vec<train_station::Tensor>) {
    let input = scenario.fixture().import().unwrap();
    let registry = CandidateRegistry::seed().unwrap();

    let output = registry
        .invoke(CandidateCall {
            name: scenario.family,
            version: "1.0.0",
            attributes: &[],
            inputs: &input,
        })
        .unwrap();

    (input, output)
}

#[test]
fn typed_optimizer_forward_fixtures_match_independent_dyadics_and_reject_each_dtype_fault() {
    for &family in FAMILIES {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| !scenario.gradient && scenario.layout != "team")
        {
            let (_, outputs) = candidate(scenario);
            assert_eq!(outputs[0].dtype().name(), scenario.dtype);
            let WorkerOutcome::Outputs(outputs) = encode_outputs(&outputs).unwrap() else {
                panic!("outputs");
            };

            let expected = scenario.expected();
            assert!(same(scenario.dtype, &outputs[0], &expected), "{scenario:?}");

            let mut bytes = expected.bytes().to_vec();
            if bytes.is_empty() {
                bytes.push(1);
            } else {
                bytes.fill(0xff);
            }

            assert!(
                !same(
                    scenario.dtype,
                    &EncodedTensor::new(expected.shape().to_vec(), bytes),
                    &expected
                ),
                "{scenario:?}"
            );
        }
    }
}

fn seed_tensor(scenario: Scenario, output: &train_station::Tensor) -> train_station::Tensor {
    let seed = scenario.seed();
    let width = crate::fixture::width_of_name(scenario.seed_dtype());
    let shape = scenario.output_shape();

    let fixture = Fixture::new(
        vec![StorageBase::typed(
            "seed",
            scenario.seed_dtype(),
            (shape.clone(), seed.bytes().to_vec()),
        )],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                shape: shape.clone(),
                byte_strides: vec![width as isize; shape.len()],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    // The wire uses F32 master seeds for half outputs; direct backward requires
    // the same output-dtype conversion performed by the worker seed decoder.
    fixture
        .import()
        .unwrap()
        .remove(0)
        .cast(output.dtype())
        .unwrap()
}

#[test]
fn nonuniform_typed_optimizer_adjoints_match_independent_conjugates_and_reject_slot_faults() {
    for &family in FAMILIES {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.gradient && scenario.layout != "team")
        {
            let (input, output) = candidate(scenario);

            output[0]
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(seed_tensor(scenario, &output[0]))
                        .with_retain(false),
                )
                .unwrap();

            let actual: Vec<_> = input
                .iter()
                .map(|input| {
                    let grad = input.grad().unwrap();
                    let WorkerOutcome::Outputs(mut output) = encode_outputs(&[grad]).unwrap()
                    else {
                        panic!("gradient");
                    };
                    GradSlot::Defined(output.remove(0))
                })
                .collect();

            let expected = scenario.gradients();
            assert!(
                same_gradients(scenario.dtype, &actual, &expected),
                "{scenario:?} first mismatched slot: {:?}",
                actual
                    .iter()
                    .zip(&expected)
                    .position(|(actual, expected)| {
                        !same_gradients(
                            scenario.dtype,
                            std::slice::from_ref(actual),
                            std::slice::from_ref(expected),
                        )
                    })
                    .map(|slot| (slot, &actual[slot], &expected[slot]))
            );

            for index in 0..expected.len() {
                let mut missing = expected.clone();
                missing[index] = GradSlot::Unused;

                assert!(
                    !same_gradients(scenario.dtype, &missing, &expected),
                    "{scenario:?} slot{index}"
                );

                let GradSlot::Defined(gradient) = &expected[index] else {
                    unreachable!();
                };
                let mut bytes = gradient.bytes().to_vec();
                if bytes.is_empty() {
                    bytes.push(1);
                } else {
                    bytes.fill(0xff);
                }
                let mut corrupted = expected.clone();
                corrupted[index] =
                    GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), bytes));

                assert!(
                    !same_gradients(scenario.dtype, &corrupted, &expected),
                    "{scenario:?} slot{index}"
                );
            }
        }
    }
}

#[test]
fn each_typed_optimizer_input_can_be_requested_without_recording_other_slots() {
    let registry = CandidateRegistry::seed().unwrap();

    for &family in FAMILIES {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.gradient && scenario.layout == "domain")
        {
            let expected = scenario.gradients();

            for requested in 0..expected.len() {
                let original = scenario.fixture().import().unwrap();
                let input: Vec<_> = original
                    .iter()
                    .enumerate()
                    .map(|(slot, input)| {
                        if slot == requested {
                            input.clone()
                        } else {
                            input.detach()
                        }
                    })
                    .collect();

                let output = registry
                    .invoke(CandidateCall {
                        name: family,
                        version: "1.0.0",
                        attributes: &[],
                        inputs: &input,
                    })
                    .unwrap();

                output[0]
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(seed_tensor(scenario, &output[0]))
                            .with_retain(false),
                    )
                    .unwrap();

                for (slot, input) in original.iter().enumerate() {
                    if slot != requested {
                        assert!(input.grad().is_none(), "{scenario:?} slot{slot}");
                        continue;
                    }

                    let gradient = input.grad().unwrap();
                    let WorkerOutcome::Outputs(mut gradient) = encode_outputs(&[gradient]).unwrap()
                    else {
                        panic!("gradient");
                    };

                    assert!(
                        same_gradients(
                            scenario.dtype,
                            &[GradSlot::Defined(gradient.remove(0))],
                            &expected[slot..slot + 1]
                        ),
                        "{scenario:?} slot{slot}"
                    );
                }
            }
        }
    }
}
