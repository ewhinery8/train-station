//! Seeded projection accuracy, demand, native parity and configuration invariance.

use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

#[cfg(feature = "libtorch-reference")]
use super::super::packed;
use super::super::{Scenario, encode, projection, scenarios};
use crate::correctness::CheckStatus;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, ProtocolLimits};

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&value| value as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn seed(scenario: &Scenario) -> Tensor {
    let seed = if scenario.brain {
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

    seed.reshape(
        &scenario
            .output
            .shape()
            .iter()
            .map(|&extent| extent as usize)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn candidate(family: &str, scenario: &Scenario) -> (Vec<EncodedTensor>, Vec<EncodedTensor>) {
    let imported = scenario
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let outputs = CandidateRegistry::seed()
        .unwrap()
        .invoke(CandidateCall {
            name: family,
            version: "1.0.0",
            attributes: &[],
            inputs: &imported.inputs,
        })
        .unwrap();

    outputs[0]
        .backward_with(BackwardOptions::new().with_seed(seed(scenario)))
        .unwrap();

    let gradients = imported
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

    (outputs.iter().map(encoded).collect(), gradients)
}

fn judge(
    family: &str,
    scenario: &Scenario,
    (outputs, gradients): &(Vec<EncodedTensor>, Vec<EncodedTensor>),
    canonical: bool,
) {
    let score = projection::compare(family, scenario, outputs, None, canonical);
    assert_eq!(
        score.status(),
        CheckStatus::Pass,
        "{family}/{} forward: {:?}",
        scenario.name,
        score.reason()
    );
    assert_eq!(gradients.len(), scenario.gradients.len());

    for (index, actual) in gradients.iter().enumerate() {
        let score = projection::compare(
            family,
            scenario,
            std::slice::from_ref(actual),
            Some(index),
            canonical,
        );
        assert_eq!(
            score.status(),
            CheckStatus::Pass,
            "{family}/{} gradient {index}: {:?}",
            scenario.name,
            score.reason()
        );
    }
}

fn features() -> Vec<CpuFeatures> {
    let host = CpuFeatures::detect();
    let mut result = vec![CpuFeatures::none()];

    if host.sse2() {
        result.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        result.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    result
}

#[test]
fn half_projections_nonuniform_vjps_match_both_oracles_and_configuration_bits() {
    for family in ["bmm", "linear"] {
        let mut count = 0;
        for scenario in scenarios(family) {
            let mut baseline = None;

            for features in features() {
                let runtime = Runtime::builder()
                    .cpu_features(features)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                let actual = runtime.enter(|| candidate(family, &scenario));
                judge(family, &scenario, &actual, true);

                if let Some(expected) = &baseline {
                    assert_eq!(&actual, expected, "{} configuration bits", scenario.name);
                } else {
                    baseline = Some(actual);
                }
            }

            count += 1;
        }

        assert!(count >= 24);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn half_projection_tail_vjps_keep_bits_across_worker_limits() {
    for family in ["bmm", "linear"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.ends_with("tail"))
        {
            let mut baseline = None;

            for features in features() {
                for workers in [1, 2, 4] {
                    let runtime = Runtime::builder()
                        .cpu_features(features)
                        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                        .install(BuiltinCpuProvider)
                        .unwrap()
                        .build()
                        .unwrap();

                    let actual = runtime.enter(|| candidate(family, &scenario));
                    judge(family, &scenario, &actual, true);

                    if let Some(expected) = &baseline {
                        assert_eq!(&actual, expected, "{} team{workers} bits", scenario.name);
                    } else {
                        baseline = Some(actual);
                    }
                }
            }
        }
    }
}

#[test]
fn half_projection_requested_subsets_publish_only_the_demanded_gradient() {
    for family in ["bmm", "linear"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.ends_with("singleton"))
        {
            for ordinal in 0..scenario.fixture.tensors().len() {
                let inputs: Vec<_> = scenario
                    .fixture
                    .import()
                    .unwrap()
                    .into_iter()
                    .enumerate()
                    .map(|(index, tensor)| tensor.requires_grad(index == ordinal).unwrap())
                    .collect();

                let output = CandidateRegistry::seed()
                    .unwrap()
                    .invoke(CandidateCall {
                        name: family,
                        version: "1.0.0",
                        attributes: &[],
                        inputs: &inputs,
                    })
                    .unwrap()
                    .remove(0);

                output
                    .backward_with(BackwardOptions::new().with_seed(seed(&scenario)))
                    .unwrap();

                for (index, input) in inputs.iter().enumerate() {
                    if index == ordinal {
                        let gradient = encoded(&input.grad().unwrap());
                        assert_eq!(
                            projection::compare(family, &scenario, &[gradient], Some(index), true)
                                .status(),
                            CheckStatus::Pass
                        );
                    } else {
                        assert!(input.grad().is_none());
                    }
                }
            }
        }
    }
}

#[test]
fn every_half_projection_row_requires_forward_and_seeded_configuration_invariance() {
    use crate::correctness::CheckKind;

    for family in ["bmm", "linear"] {
        let cases = super::super::cases(family).unwrap();
        assert!(cases.len() >= 48);

        for case in cases {
            assert!(case.checks.contains(&CheckKind::CanonicalInvariance));
            if case.derivative_order == 1 {
                assert!(case.checks.contains(&CheckKind::GradientOracle));
                assert!(case.seed.is_some());
            } else {
                assert!(case.checks.contains(&CheckKind::AccuracyOracle));
            }
        }
    }
}

#[test]
fn half_projection_checker_rejects_rounding_class_sign_width_shape_and_gradient_faults() {
    for family in ["bmm", "linear"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.ends_with("tail"))
        {
            let mut corrupt = scenario.output.bytes().to_vec();
            corrupt[..2].copy_from_slice(&encode(64.0, scenario.brain).to_le_bytes());
            let value_fault = EncodedTensor::new(scenario.output.shape().to_vec(), corrupt);

            for canonical in [false, true] {
                assert_eq!(
                    projection::compare(
                        family,
                        &scenario,
                        std::slice::from_ref(&value_fault),
                        None,
                        canonical
                    )
                    .status(),
                    CheckStatus::Fail
                );
            }

            for fault in [
                EncodedTensor::new(vec![1], scenario.output.bytes().to_vec()),
                EncodedTensor::new(scenario.output.shape().to_vec(), vec![0; 3]),
            ] {
                assert_eq!(
                    projection::compare(family, &scenario, &[fault], None, true).status(),
                    CheckStatus::Fail
                );
            }

            let mut corrupt = scenario.gradients[1].bytes().to_vec();
            corrupt[..2].copy_from_slice(&encode(64.0, scenario.brain).to_le_bytes());
            let fault = EncodedTensor::new(scenario.gradients[1].shape().to_vec(), corrupt);
            assert_eq!(
                projection::compare(family, &scenario, &[fault], Some(1), false).status(),
                CheckStatus::Fail
            );
        }

        for scenario in scenarios(family).into_iter().filter(|scenario| {
            scenario.name.ends_with("signed_zero") || scenario.name.ends_with("nonfinite")
        }) {
            let mut bytes = scenario.output.bytes().to_vec();

            if scenario.name.ends_with("nonfinite") {
                bytes.fill(0);
            } else {
                bytes[1] ^= 0x80;
            }

            let fault = EncodedTensor::new(scenario.output.shape().to_vec(), bytes);
            assert_eq!(
                projection::compare(family, &scenario, &[fault], None, true).status(),
                CheckStatus::Fail
            );
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_projection_native_forward_and_seeded_vjps_pass_contraction_bounds() {
    use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome, probe_native_case};

    for family in ["bmm", "linear"] {
        for scenario in scenarios(family) {
            let shape: Vec<_> = scenario
                .output
                .shape()
                .iter()
                .map(|&extent| extent as usize)
                .collect();

            let request = CaseRequest::new(
                &scenario.name,
                (family, "1.0.0"),
                (vec![], scenario.fixture.encode().unwrap()),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(packed(&scenario.seed, &shape, scenario.brain, true));

            let WorkerOutcome::Checked { outputs, grads, .. } =
                probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap()
            else {
                panic!("native projection missing checked outcome");
            };

            let gradients = grads
                .into_iter()
                .map(|slot| {
                    let GradSlot::Defined(tensor) = slot else {
                        panic!("native projection missing gradient");
                    };
                    tensor
                })
                .collect();

            judge(family, &scenario, &(outputs, gradients), false);
        }
    }
}
