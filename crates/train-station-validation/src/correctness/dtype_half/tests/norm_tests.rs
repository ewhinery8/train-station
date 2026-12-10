//! Norm oracle faults, seeded gradients and native parity source.

use train_station::{BackwardOptions, Bf16, F16, Tensor};

use super::super::{Scenario, compare_power, encode, scenarios};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, ProtocolLimits};

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn seed(scenario: &Scenario) -> Tensor {
    let tensor = if scenario.brain {
        Tensor::from_slice(
            &scenario
                .seed
                .iter()
                .map(|&value| Bf16::from_bits(encode(f64::from(value), true)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    } else {
        Tensor::from_slice(
            &scenario
                .seed
                .iter()
                .map(|&value| F16::from_bits(encode(f64::from(value), false)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    tensor
        .reshape(
            &scenario
                .output
                .shape()
                .iter()
                .map(|&extent| extent as usize)
                .collect::<Vec<_>>(),
        )
        .unwrap()
}

fn judge(scenario: &Scenario, outputs: &[EncodedTensor], gradients: &[EncodedTensor]) {
    let score = compare_power(
        outputs,
        std::slice::from_ref(&scenario.output),
        scenario.brain,
    );
    assert_eq!(
        score.status(),
        CheckStatus::Pass,
        "{}: {:?}",
        scenario.name,
        score.reason()
    );
    let score = compare_power(gradients, &scenario.gradients, scenario.brain);
    assert_eq!(
        score.status(),
        CheckStatus::Pass,
        "{} gradients: {:?}",
        scenario.name,
        score.reason()
    );
}

#[test]
fn half_norm_nonuniform_vjps_match_single_store_oracle() {
    let registry = CandidateRegistry::seed().unwrap();
    let family = "norm";
    for scenario in scenarios(family) {
        let imported = scenario
            .fixture
            .import_tracked(ProtocolLimits::DEFAULT)
            .unwrap();

        let outputs = registry
            .invoke(CandidateCall {
                name: family,
                version: "1.0.0",
                attributes: &scenario.attributes,
                inputs: &imported.inputs,
            })
            .unwrap();

        outputs[0]
            .backward_with(BackwardOptions::new().with_seed(seed(&scenario)))
            .unwrap();

        let gradients: Vec<_> = imported
            .leaves
            .iter()
            .map(|leaf| {
                let gradient = leaf.as_ref().unwrap().grad().unwrap();
                assert_eq!(
                    gradient.dtype().name(),
                    if scenario.brain { "bf16" } else { "f16" }
                );
                encoded(&gradient)
            })
            .collect();

        judge(
            &scenario,
            &outputs.iter().map(encoded).collect::<Vec<_>>(),
            &gradients,
        );
    }

    for case in super::super::cases(family).unwrap() {
        assert!(case.checks.contains(&CheckKind::CanonicalInvariance));
        assert!(case.checks.contains(if case.derivative_order == 0 {
            &CheckKind::AccuracyOracle
        } else {
            &CheckKind::GradientOracle
        }));
    }
}

#[test]
fn half_norm_checker_rejects_forward_gradient_class_and_sign_faults() {
    let family = "norm";
    for scenario in scenarios(family)
        .into_iter()
        .filter(|scenario| scenario.name.ends_with("rows_keepdimfalse"))
    {
        for expected in [
            std::slice::from_ref(&scenario.output),
            scenario.gradients.as_slice(),
        ] {
            let mut bytes = expected[0].bytes().to_vec();
            bytes[0] ^= 1;
            let fault = EncodedTensor::new(expected[0].shape().to_vec(), bytes);
            assert_eq!(
                compare_power(&[fault], expected, scenario.brain).status(),
                CheckStatus::Fail
            );
        }
    }

    for scenario in scenarios(family)
        .into_iter()
        .filter(|scenario| scenario.name.ends_with("nan") || scenario.name.ends_with("zero_vector"))
    {
        let bytes = if scenario.name.ends_with("nan") {
            encode(0.0, scenario.brain).to_le_bytes().to_vec()
        } else {
            encode(-0.0, scenario.brain).to_le_bytes().to_vec()
        };
        let fault = EncodedTensor::new(scenario.output.shape().to_vec(), bytes);
        assert_eq!(
            compare_power(
                &[fault],
                std::slice::from_ref(&scenario.output),
                scenario.brain
            )
            .status(),
            CheckStatus::Fail
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_norm_native_forward_and_seeded_vjps_match_dyadic_oracle_except_undefined_p0() {
    use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome, probe_native_case};

    let family = "norm";
    for scenario in scenarios(family)
        .into_iter()
        .filter(|scenario| !super::super::norm::is_zero_divergence(scenario, 1))
    {
        let shape: Vec<_> = scenario
            .output
            .shape()
            .iter()
            .map(|&extent| extent as usize)
            .collect();

        let request = CaseRequest::new(
            &scenario.name,
            (family, "1.0.0"),
            (
                scenario.attributes.clone(),
                scenario.fixture.encode().unwrap(),
            ),
        )
        .with_run_kind(RunKind::Vjp)
        .with_seed(super::super::packed(
            &scenario.seed,
            &shape,
            scenario.brain,
            true,
        ));

        let WorkerOutcome::Checked { outputs, grads, .. } =
            probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap()
        else {
            panic!("native norm missing checked outcome");
        };

        let gradients: Vec<_> = grads
            .into_iter()
            .map(|slot| {
                let GradSlot::Defined(tensor) = slot else {
                    panic!("native norm missing gradient");
                };
                tensor
            })
            .collect();

        judge(&scenario, &outputs, &gradients);
    }
}

#[test]
fn half_norm_cases_cover_each_cell_and_name_the_undefined_p0_divergence() {
    use std::collections::BTreeSet;

    use crate::correctness::tests::{assert_cases_match_rows, rows_of};

    let cases = super::super::cases("norm").unwrap();
    let ids: BTreeSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(ids.len(), cases.len());
    let ledger = crate::correctness::shipping_ledger();
    for dtype in ["f16", "bf16"] {
        let required = rows_of(&ledger, "norm", Some(dtype));
        let selected: Vec<_> = cases
            .iter()
            .filter(|case| case.fixture.bases()[0].dtype() == dtype)
            .cloned()
            .collect();
        assert_cases_match_rows("norm", &required, &selected);
        for suffix in [
            "width_0",
            "width_1",
            "width_1025",
            "zero_vector",
            "infinity",
            "square_overflow",
            "multiple_axes",
            "transposed",
            "offset",
            "expanded",
        ] {
            assert!(
                selected.iter().any(|case| case.scenario.ends_with(suffix)),
                "{dtype}/{suffix}"
            );
        }

        let divergence = selected
            .iter()
            .find(|case| case.derivative_order == 1 && case.scenario.ends_with("dense_zero_p0"))
            .unwrap();
        assert_eq!(divergence.equivalence, "workspace_divergence");
        assert!(!divergence.checks.contains(&CheckKind::Vjp));
        assert!(divergence.checks.contains(&CheckKind::GradientState));
    }
}

#[test]
fn half_norm_saved_output_and_single_store_gradient_faults_are_rejected() {
    use super::super::decode;

    let tensor = |values: &[f32], brain| {
        if brain {
            Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| Bf16::from_bits(encode(f64::from(value), true)))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        } else {
            Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| F16::from_bits(encode(f64::from(value), false)))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        }
    };

    for brain in [false, true] {
        let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;
        let mut saved_precision_faults = 0;
        let mut intermediate_rounding_faults = 0;

        // The [1, 2] row exposes saved-norm precision in both half formats;
        // sqrt(2) alone hides that fault at BF16's final store, and 5 is exact.
        for values in [[1.0f32, 1.0], [3.0, 4.0], [1.0, 2.0]] {
            let norm = (values[0] * values[0] + values[1] * values[1]).sqrt();
            let stored = rounded(norm);
            for step in 1..=64 {
                let scale = step as f32 * 0.03125;
                let input = tensor(&values, brain).requires_grad(true).unwrap();
                input
                    .norm_dims(&train_station::NormOptions::new(2.0, None, false))
                    .unwrap()
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(tensor(&[scale], brain).reshape(&[]).unwrap()),
                    )
                    .unwrap();

                let expected = super::super::packed(
                    &values.map(|value| scale * (value / stored)),
                    &[2],
                    brain,
                    false,
                );
                let actual = encoded(&input.grad().unwrap());
                assert_eq!(
                    compare_power(&[actual], std::slice::from_ref(&expected), brain).status(),
                    CheckStatus::Pass
                );

                for (wrong, count) in [
                    (
                        values.map(|value| scale * (value / norm)),
                        &mut saved_precision_faults,
                    ),
                    (
                        values.map(|value| scale * rounded(value / stored)),
                        &mut intermediate_rounding_faults,
                    ),
                ] {
                    let fault = super::super::packed(&wrong, &[2], brain, false);
                    if fault != expected {
                        *count += 1;
                        assert_eq!(
                            compare_power(&[fault], std::slice::from_ref(&expected), brain)
                                .status(),
                            CheckStatus::Fail
                        );
                    }
                }
            }
        }

        assert!(saved_precision_faults > 0);
        assert!(intermediate_rounding_faults > 0);
    }
}
