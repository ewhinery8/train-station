use super::{DIFFERENTIABLE, DTYPES, SelectionScenario, cases, ledger_rows, scenarios};
use crate::contract::{GatherValidation, IndexSelectValidation, ValidationOperation};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::oracle::eval_select::typed;
use crate::correctness::{ObligationKind, shipping_ledger};
use crate::worker::{EncodedTensor, GradSlot, ProtocolLimits};

#[test]
fn typed_selection_cells_fixtures_cases_and_ledger_are_complete() {
    assert_eq!(ledger_rows().len(), 552);
    let ledger = shipping_ledger();
    for family in ["gather", "index_select"] {
        let scenarios = scenarios(family);
        assert_eq!(scenarios.len(), if family == "gather" { 274 } else { 278 });
        for &dtype in DTYPES {
            for index_dtype in ["i32", "i64"] {
                for layout in [
                    "empty",
                    "singleton",
                    "tail",
                    "edges",
                    "negative",
                    "bool_index",
                    "u8_index",
                ] {
                    assert!(scenarios.iter().any(|scenario| scenario.dtype == dtype
                        && scenario.index_dtype == index_dtype
                        && scenario.layout == layout
                        && !scenario.gradient));
                }
                if DIFFERENTIABLE.contains(&dtype) {
                    for layout in ["empty", "singleton", "duplicates"] {
                        assert!(scenarios.iter().any(|scenario| scenario.dtype == dtype
                            && scenario.index_dtype == index_dtype
                            && scenario.layout == layout
                            && scenario.gradient));
                    }
                }
            }
        }

        for case in cases(family) {
            case.fixture.encode().unwrap();
            assert!(
                ledger
                    .rows()
                    .iter()
                    .any(|row| case.obligation_ids.iter().any(|id| id == row.id()))
            );
        }
    }
}

#[test]
fn typed_selection_source_maps_reject_forward_and_vjp_faults_in_every_cell() {
    for family in ["gather", "index_select"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.error().is_none())
        {
            let expected = typed::forward(&scenario);
            assert!(judge_outputs(std::slice::from_ref(&expected), &expected));
            assert!(!judge_outputs(&[], &expected));
            assert!(!judge_outputs(
                &[EncodedTensor::new(vec![999], expected.bytes().to_vec())],
                &expected
            ));

            if !expected.bytes().is_empty() {
                let mut bytes = expected.bytes().to_vec();
                bytes[0] ^= 1;
                assert!(!judge_outputs(
                    &[EncodedTensor::new(expected.shape().to_vec(), bytes)],
                    &expected
                ));

                if scenario.dtype.starts_with('c') {
                    let mut bytes = expected.bytes().to_vec();
                    bytes[crate::fixture::width_of_name(scenario.dtype) / 2] ^= 1;
                    assert!(!judge_outputs(
                        &[EncodedTensor::new(expected.shape().to_vec(), bytes)],
                        &expected
                    ));
                }
            }

            if scenario.gradient {
                let expected = typed::gradients(&scenario);
                assert!(judge_grads(&expected, &expected));
                assert!(!judge_grads(
                    &[GradSlot::Unused, expected[0].clone()],
                    &expected
                ));
                let GradSlot::Defined(gradient) = &expected[0] else {
                    unreachable!()
                };
                let mut bytes = gradient.bytes().to_vec();
                bytes[0] ^= 1;
                assert!(!judge_grads(
                    &[
                        GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), bytes)),
                        GradSlot::Unused
                    ],
                    &expected
                ));

                if scenario.dtype.starts_with('c') {
                    let mut bytes = gradient.bytes().to_vec();
                    bytes[crate::fixture::width_of_name(scenario.dtype) / 2] ^= 1;
                    assert!(!judge_grads(
                        &[
                            GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), bytes)),
                            GradSlot::Unused
                        ],
                        &expected
                    ));
                }
            }
        }
    }
}

fn seed(scenario: &SelectionScenario, output: &train_station::Tensor) -> train_station::Tensor {
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let wire = scenario.seed();
    let dtype = if matches!(scenario.dtype, "f16" | "bf16") {
        "f32"
    } else {
        scenario.dtype
    };
    let shape: Vec<_> = wire.shape().iter().map(|&extent| extent as usize).collect();

    Fixture::new(
        vec![StorageBase::typed(
            "seed",
            dtype,
            (shape.clone(), wire.bytes().to_vec()),
        )],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                shape,
                byte_strides: vec![crate::fixture::width_of_name(dtype) as isize],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
    .import()
    .unwrap()[0]
        .cast(output.dtype())
        .unwrap()
}

#[test]
fn typed_selection_candidate_satisfies_encoded_forward_errors_and_seeded_vjp_oracles() {
    for family in ["gather", "index_select"] {
        for scenario in scenarios(family) {
            let imported = scenario
                .fixture()
                .import_tracked(ProtocolLimits::DEFAULT)
                .unwrap();
            let result = if family == "gather" {
                GatherValidation::candidate(&0, &imported.inputs)
            } else {
                IndexSelectValidation::candidate(&0, &imported.inputs)
            };

            if let Some(kind) = scenario.error() {
                let failure = result.and_then(|outputs| {
                    crate::worker::process::encode_tensor_bytes(&outputs[0]).map(|_| outputs)
                });
                assert_eq!(
                    failure
                        .expect_err("invalid selection must fail")
                        .operation_kind(),
                    Some(kind),
                    "{}",
                    scenario.name
                );
                continue;
            }

            let outputs = result.unwrap();
            let bytes = crate::worker::process::encode_tensor_bytes(&outputs[0]).unwrap();
            assert_eq!(
                bytes,
                typed::forward(&scenario).bytes(),
                "{}",
                scenario.name
            );

            if scenario.gradient {
                outputs[0]
                    .backward_with(
                        train_station::BackwardOptions::new()
                            .with_seed(seed(&scenario, &outputs[0]))
                            .with_retain(false),
                    )
                    .unwrap();

                let gradient = imported.leaves[0].as_ref().unwrap().grad().unwrap();
                let GradSlot::Defined(expected) = &typed::gradients(&scenario)[0] else {
                    unreachable!()
                };

                assert_eq!(
                    crate::worker::process::encode_tensor_bytes(&gradient).unwrap(),
                    expected.bytes(),
                    "{}",
                    scenario.name
                );
                assert_eq!(gradient.dtype().name(), scenario.dtype);
            }
        }
    }
}

#[test]
fn half_index_add_rounding_boundary_is_an_explicit_f32_once_divergence() {
    for scenario in scenarios("index_select")
        .into_iter()
        .filter(SelectionScenario::half_divergence)
    {
        assert_eq!(scenario.row().kind(), ObligationKind::WorkspaceDivergence);
        let GradSlot::Defined(expected) = &typed::gradients(&scenario)[0] else {
            unreachable!()
        };
        let bits = u16::from_le_bytes(expected.bytes()[..2].try_into().unwrap());
        assert_eq!(
            bits,
            if scenario.dtype == "f16" {
                0x3c00
            } else {
                0x3f80
            }
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn typed_selection_native_cross_product_and_seeded_vjps_keep_rounding_divergence_visible() {
    use crate::worker::{CaseRequest, RunKind, WorkerOutcome};

    let mut checked = 0;
    let mut divergences = 0;
    for family in ["gather", "index_select"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.has_reference() && scenario.error().is_none())
        {
            let mut request = CaseRequest::new(
                &scenario.name,
                (family, "1.0.0"),
                (
                    0i64.to_le_bytes().to_vec(),
                    scenario.fixture().encode().unwrap(),
                ),
            );

            if scenario.gradient {
                request = request
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(scenario.seed());
            }

            let native =
                crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();

            let (outputs, grads) = match native {
                WorkerOutcome::Outputs(outputs) => (outputs, Vec::new()),
                WorkerOutcome::Checked { outputs, grads, .. } => (outputs, grads),
                other => panic!("{}: {other:?}", scenario.name),
            };

            assert!(
                judge_outputs(&outputs, &typed::forward(&scenario)),
                "{}",
                scenario.name
            );

            if scenario.half_divergence() {
                let expected_native = vec![
                    GradSlot::Defined(EncodedTensor::new(vec![17], vec![0; 34])),
                    GradSlot::Unused,
                ];
                assert!(
                    judge_grads(&grads, &expected_native),
                    "{} native rounding changed",
                    scenario.name
                );
                assert!(!judge_grads(&grads, &typed::gradients(&scenario)));
                divergences += 1;
            } else if scenario.gradient {
                assert!(
                    judge_grads(&grads, &typed::gradients(&scenario)),
                    "{}",
                    scenario.name
                );
            }

            checked += 1;
        }
    }

    assert_eq!(checked, 316);
    assert_eq!(divergences, 4);
}
