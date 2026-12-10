//! Typed convolution parity, independent bounds, requested leaves and planted faults.
use train_station::{BackwardOptions, Tensor};

use super::super::{dtypes, typed_oracle};
use crate::correctness::SeedCase;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, GradSlot, ProtocolLimits};

mod candidate_checks;
mod large_k;
mod native_diagnostics;
mod native_staging;
mod selection;

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn selected(case: &SeedCase) -> bool {
    if matches!(
        crate::correctness::conv::dtype(case),
        "f32" | "c64" | "c128"
    ) || case.expected_error
    {
        return false;
    }

    [
        "grouped_bias",
        "input_only",
        "weight_only",
        "bias_only",
        "single_position",
        "point_special",
        "seed_special",
        "empty_batch",
        "zero_channels",
        "offset",
        "reversed",
        "strided_weight",
        "channels_last",
        "large_k",
        "strided_inf_weight",
        "padded_inf_weight",
    ]
    .iter()
    .any(|name| case.scenario.ends_with(&format!("_{name}")))
}

fn candidate(
    case: &SeedCase,
    targets: &typed_oracle::Targets,
) -> (Vec<EncodedTensor>, Vec<GradSlot>) {
    let imported = case
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let outputs = CandidateRegistry::seed()
        .unwrap()
        .invoke(CandidateCall {
            name: case.contract.name(),
            version: case.contract.semantic_version(),
            attributes: &case.attributes,
            inputs: &imported.inputs,
        })
        .unwrap();

    if case.derivative_order == 1 {
        let dtype = crate::correctness::conv::dtype(case);
        let shape: Vec<_> = targets
            .output_shape
            .iter()
            .map(|&extent| extent as usize)
            .collect();

        let seed = if dtype == "f64" {
            Tensor::from_iter(case.seed_wide.clone().unwrap(), &shape).unwrap()
        } else {
            Tensor::from_iter(case.seed.clone().unwrap(), &shape)
                .unwrap()
                .cast(outputs[0].dtype())
                .unwrap()
        };

        outputs[0]
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();
    }

    let gradients = if case.derivative_order == 0 {
        Vec::new()
    } else {
        imported
            .leaves
            .iter()
            .map(|leaf| match leaf {
                None => GradSlot::Unused,
                Some(leaf) => {
                    let gradient = leaf.grad().expect("requested convolution leaf gradient");
                    assert_eq!(gradient.dtype(), leaf.dtype());
                    GradSlot::Defined(encoded(&gradient))
                }
            })
            .collect()
    };

    (outputs.iter().map(encoded).collect(), gradients)
}

#[test]
fn typed_convolution_forward_and_seeded_vjps_match_independent_edge_sums() {
    let selection = selection::Selection::from_env();
    let mut matched_cases = Vec::new();
    let census = std::env::var("TS_TEST_CONV_CENSUS").as_deref() == Ok("1");
    let mut checked_cases = 0;
    let mut failures = Vec::new();

    for family in ["conv1d", "conv2d"] {
        let cases = crate::correctness::conv::cases(family).unwrap();
        for case in cases.iter().filter(|case| {
            let in_scope = if census {
                census_selected(case)
            } else {
                selected(case)
            };
            in_scope && selection.includes(&case.case_id)
        }) {
            checked_cases += 1;
            matched_cases.push(case.case_id.clone());

            if census {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    candidate_checks::check(case)
                }));
                if result.is_err() {
                    native_diagnostics::line(format_args!(
                        "candidate-conv-case={} result=fail",
                        case.case_id
                    ));
                    failures.push(case.case_id.clone());
                } else {
                    native_diagnostics::line(format_args!(
                        "candidate-conv-case={} result=pass",
                        case.case_id
                    ));
                }
            } else {
                candidate_checks::check(case);
            }
        }
    }

    assert!(
        checked_cases > 0,
        "TS_TEST_CONV_CASE matched no typed convolution case"
    );
    selection.assert_matched(&matched_cases);
    native_diagnostics::line(format_args!(
        "typed candidate convolution checked_cases={checked_cases} failures={failures:?}"
    ));
    assert!(
        failures.is_empty(),
        "candidate convolution failures: {failures:?}"
    );
}

fn census_selected(case: &SeedCase) -> bool {
    matches!(
        crate::correctness::conv::dtype(case),
        "f64" | "f16" | "bf16"
    ) && !case.expected_error
}

#[test]
fn typed_convolution_checkers_reject_value_slot_shape_and_width_faults() {
    let mut checked_cases = 0;

    for family in ["conv1d", "conv2d"] {
        for case in crate::correctness::conv::cases(family)
            .unwrap()
            .iter()
            .filter(|case| {
                selected(case)
                    && case.derivative_order == 1
                    && case.scenario.ends_with("_grouped_bias")
            })
        {
            let targets = typed_oracle::targets(case).unwrap();
            let dtype = crate::correctness::conv::dtype(case);
            let (outputs, gradients) = candidate(case, &targets);

            assert!(
                typed_oracle::gradients_accept(case, &gradients, &targets),
                "{} honest gradients",
                case.case_id
            );

            let corrupt = |tensor: &EncodedTensor| {
                let mut values = dtypes::decode(dtype, tensor.bytes());
                values[0] += 64.0;
                EncodedTensor::new(tensor.shape().to_vec(), dtypes::encode(dtype, &values))
            };
            assert!(!typed_oracle::accepts(
                dtype,
                &corrupt(&outputs[0]),
                &targets.output
            ));
            assert!(!typed_oracle::accepts(
                dtype,
                &EncodedTensor::new(outputs[0].shape().to_vec(), vec![0; 3]),
                &targets.output
            ));

            for ordinal in 0..gradients.len() {
                let mut wrong = gradients.clone();
                let GradSlot::Defined(gradient) = &gradients[ordinal] else {
                    panic!("tracked slot")
                };
                wrong[ordinal] = GradSlot::Defined(corrupt(gradient));
                assert!(!typed_oracle::gradients_accept(case, &wrong, &targets));
                wrong[ordinal] = GradSlot::Unused;
                assert!(!typed_oracle::gradients_accept(case, &wrong, &targets));
                wrong[ordinal] =
                    GradSlot::Defined(EncodedTensor::new(vec![1], gradient.bytes().to_vec()));
                assert!(!typed_oracle::gradients_accept(case, &wrong, &targets));
            }

            checked_cases += 1;
        }
    }

    assert_eq!(checked_cases, 6, "two families by three real dtypes");
}

#[test]
fn every_new_convolution_cell_requires_edges_nonuniform_vjp_and_invariance() {
    use crate::correctness::CheckKind;
    for family in ["conv1d", "conv2d"] {
        let cases = crate::correctness::conv::cases(family).unwrap();
        for dtype in ["f64", "f16", "bf16"] {
            let typed: Vec<_> = cases
                .iter()
                .filter(|case| crate::correctness::conv::dtype(case) == dtype)
                .collect();

            for name in [
                "single_position",
                "point_special",
                "empty_batch",
                "grouped_bias",
            ] {
                assert!(
                    typed
                        .iter()
                        .any(|case| case.scenario.ends_with(&format!("_{name}")))
                );
            }

            for case in typed.into_iter().filter(|case| !case.expected_error) {
                assert!(case.checks.contains(&CheckKind::CanonicalInvariance));
                if case.derivative_order == 1 {
                    assert!(case.checks.contains(&CheckKind::GradientOracle));
                    assert!(case.seed.as_ref().is_some_and(|seed| {
                        seed.is_empty()
                            || seed
                                .windows(2)
                                .any(|pair| pair[0].to_bits() != pair[1].to_bits())
                            || seed.len() == 1
                    }));
                } else {
                    assert!(case.checks.contains(&CheckKind::AccuracyOracle));
                }
            }
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn typed_convolution_native_forward_and_seeded_vjps_pass_contraction_bounds() {
    let selection = selection::Selection::from_env();
    let mut matched_cases = Vec::new();
    let census = std::env::var("TS_TEST_CONV_CENSUS").as_deref() == Ok("1");
    let mut checked_cases = 0;
    let mut failures = Vec::new();

    for family in ["conv1d", "conv2d"] {
        for case in crate::correctness::conv::cases(family)
            .unwrap()
            .iter()
            .filter(|case| {
                let in_scope = if census {
                    matches!(
                        crate::correctness::conv::dtype(case),
                        "f64" | "f16" | "bf16"
                    ) && !case.expected_error
                } else {
                    selected(case)
                };
                in_scope && selection.includes(&case.case_id)
            })
        {
            checked_cases += 1;
            matched_cases.push(case.case_id.clone());

            if census {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    check_native_case(case)
                }));
                if result.is_err() {
                    native_diagnostics::line(format_args!(
                        "native-conv-case={} result=fail",
                        case.case_id
                    ));
                    failures.push(case.case_id.clone());
                } else {
                    native_diagnostics::line(format_args!(
                        "native-conv-case={} result=pass",
                        case.case_id
                    ));
                }
            } else {
                check_native_case(case);
            }
        }
    }

    assert!(
        checked_cases > 0,
        "TS_TEST_CONV_CASE matched no typed convolution case"
    );
    selection.assert_matched(&matched_cases);
    native_diagnostics::line(format_args!(
        "typed native convolution checked_cases={checked_cases} failures={failures:?}"
    ));
    assert!(
        failures.is_empty(),
        "native convolution failures: {failures:?}"
    );
}

#[cfg(feature = "libtorch-reference")]
fn check_native_case(case: &SeedCase) {
    use crate::worker::{CaseRequest, RunKind, WorkerOutcome, probe_native_case};

    let targets = typed_oracle::targets(case).unwrap();
    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode().unwrap()),
    );

    if case.derivative_order == 1 {
        let seed = if let Some(seed) = &case.seed_wide {
            dtypes::encode("f64", seed)
        } else {
            case.seed
                .as_ref()
                .unwrap()
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };

        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(targets.output_shape.clone(), seed));
    }

    let native = probe_native_case(&request, ProtocolLimits::DEFAULT)
        .unwrap_or_else(|error| panic!("{} native typed convolution: {error:?}", case.case_id));

    let (outputs, grads) = match native {
        WorkerOutcome::Outputs(outputs) if case.derivative_order == 0 => (outputs, Vec::new()),
        WorkerOutcome::Checked { outputs, grads, .. } => (outputs, grads),
        outcome => panic!("{} native typed convolution: {outcome:?}", case.case_id),
    };

    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), targets.output_shape);
    assert!(
        typed_oracle::accepts(
            crate::correctness::conv::dtype(case),
            &outputs[0],
            &targets.output
        ),
        "{} native forward",
        case.case_id
    );
    if case.derivative_order == 1 {
        let accepted = typed_oracle::native_gradients_accept(case, &grads, &targets);

        if !accepted || std::env::var("TS_TEST_CONV_DUMP").as_deref() == Ok("1") {
            native_diagnostics::trace(case, (&grads, &targets));
        }
        if !accepted && std::env::var("TS_TEST_CONV_COMPARE_LAYOUTS").as_deref() == Ok("1") {
            native_diagnostics::equivalent_layouts(case, &request);
        }

        assert!(
            typed_oracle::native_gradients_accept(case, &grads, &targets),
            "{} native gradients",
            case.case_id
        );
    }
}

#[test]
fn native_bf16_layout_fold_accepts_only_the_two_proved_pairs_and_keeps_other_gates() {
    let case = crate::correctness::conv::cases("conv1d")
        .unwrap()
        .into_iter()
        .find(|case| case.case_id == "bf16-conv1d-strided_weight-1")
        .unwrap();

    let targets = typed_oracle::targets(&case).unwrap();
    let (_, canonical) = candidate(&case, &targets);
    assert!(typed_oracle::gradients_accept(&case, &canonical, &targets));
    assert!(typed_oracle::native_gradients_accept(
        &case, &canonical, &targets
    ));

    assert_eq!([-177, -196, 47].into_iter().sum::<i32>(), -326);
    assert_eq!([-229, -148, 79].into_iter().sum::<i32>(), -298);

    let replace = |slots: &[GradSlot], pair: [u16; 2]| {
        let mut slots = slots.to_vec();
        let GradSlot::Defined(input) = &slots[0] else {
            panic!("input gradient")
        };
        let mut bytes = input.bytes().to_vec();
        for (index, value) in [23, 26].into_iter().zip(pair) {
            bytes[index * 2..index * 2 + 2].copy_from_slice(&value.to_le_bytes());
        }
        slots[0] = GradSlot::Defined(EncodedTensor::new(input.shape().to_vec(), bytes));
        slots
    };

    let staged = replace(&canonical, [0xbfa2, 0xbf94]);
    assert!(!typed_oracle::gradients_accept(&case, &staged, &targets));
    assert!(typed_oracle::native_gradients_accept(
        &case, &staged, &targets
    ));

    for pair in [[0xbfa3, 0xbf94], [0xbfa2, 0xbf95], [0xbfa1, 0xbf94]] {
        assert!(!typed_oracle::native_gradients_accept(
            &case,
            &replace(&canonical, pair),
            &targets
        ));
    }

    for ordinal in 0..staged.len() {
        let mut fault = staged.clone();
        let GradSlot::Defined(original) = &staged[ordinal] else {
            panic!("tracked gradient")
        };
        let mut bytes = original.bytes().to_vec();
        bytes[..2].copy_from_slice(&dtypes::encode("bf16", &[64.0]));
        fault[ordinal] = GradSlot::Defined(EncodedTensor::new(original.shape().to_vec(), bytes));

        assert!(!typed_oracle::native_gradients_accept(
            &case, &fault, &targets
        ));
        fault[ordinal] = GradSlot::Unused;
        assert!(!typed_oracle::native_gradients_accept(
            &case, &fault, &targets
        ));
        fault[ordinal] =
            GradSlot::Defined(EncodedTensor::new(vec![999], original.bytes().to_vec()));
        assert!(!typed_oracle::native_gradients_accept(
            &case, &fault, &targets
        ));
    }

    let mut foreign = case.clone();
    foreign.case_id = "bf16-conv1d-grouped_bias-1".into();
    assert!(!typed_oracle::native_layout_divergence(&foreign));
    assert!(!typed_oracle::native_gradients_accept(
        &foreign, &staged, &targets
    ));
}

#[test]
fn typed_convolution_oracle_rejects_flushing_exact_subnormal_outputs() {
    for family in ["conv1d", "conv2d"] {
        for case in crate::correctness::conv::cases(family)
            .unwrap()
            .iter()
            .filter(|case| case.derivative_order == 0 && case.scenario.ends_with("_point_special"))
        {
            let targets = typed_oracle::targets(case).unwrap();
            let dtype = crate::correctness::conv::dtype(case);
            let (outputs, _) = candidate(case, &targets);
            assert!(typed_oracle::accepts(dtype, &outputs[0], &targets.output));

            let mut values = dtypes::decode(dtype, outputs[0].bytes());
            assert!(
                values
                    .iter()
                    .any(|value| value.is_finite() && *value != 0.0)
            );

            for value in &mut values {
                if value.is_finite() {
                    *value = 0.0;
                }
            }

            let fault =
                EncodedTensor::new(outputs[0].shape().to_vec(), dtypes::encode(dtype, &values));
            assert!(
                !typed_oracle::accepts(dtype, &fault, &targets.output),
                "{dtype} subnormal flush was accepted"
            );
        }
    }
}
