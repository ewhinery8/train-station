//! Moment oracle faults, seeded gradients and native parity source.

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
fn half_moment_nonuniform_vjps_match_single_store_oracle() {
    let registry = CandidateRegistry::seed().unwrap();
    for family in ["var", "std"] {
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
}

#[test]
fn half_moment_checker_rejects_forward_gradient_class_and_sign_faults() {
    for family in ["var", "std"] {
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

        for scenario in scenarios(family).into_iter().filter(|scenario| {
            scenario.name.ends_with("nan") || scenario.name.ends_with("signed_zero")
        }) {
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
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_moment_native_forward_and_seeded_vjps_match_dyadic_oracle() {
    use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome, probe_native_case};

    for family in ["var", "std"] {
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
                panic!("native moment missing checked outcome");
            };

            let gradients: Vec<_> = grads
                .into_iter()
                .map(|slot| {
                    let GradSlot::Defined(tensor) = slot else {
                        panic!("native moment missing gradient");
                    };
                    tensor
                })
                .collect();

            judge(&scenario, &outputs, &gradients);
        }
    }
}

#[test]
fn half_std_uses_saved_half_output_and_rounds_the_vjp_only_once() {
    use super::super::{decode, sum};

    let half = |value: f32, brain| decode(encode(f64::from(value), brain), brain) as f32;
    for brain in [false, true] {
        let mut saved_output_faults = 0;
        let mut staged_gradient_faults = 0;

        for values in [[-1.0f32, 0.0, 2.0], [0.25, 1.5, -2.0]] {
            let mean = sum(&values) / 3.0;
            let squares: Vec<_> = values
                .iter()
                .map(|&value| {
                    let delta = value - mean;
                    delta * delta
                })
                .collect();
            let unrounded_std = (sum(&squares) / 2.0).sqrt();
            let saved_std = half(unrounded_std, brain);

            for step in 1..=64 {
                let seed_value = step as f32 * 0.03125;
                let input = if brain {
                    Tensor::from_slice(
                        &values.map(|value| Bf16::from_bits(encode(f64::from(value), true))),
                    )
                    .unwrap()
                } else {
                    Tensor::from_slice(
                        &values.map(|value| F16::from_bits(encode(f64::from(value), false))),
                    )
                    .unwrap()
                }
                .requires_grad(true)
                .unwrap();

                let output = input
                    .std_dims(&train_station::VarOptions::new([0], false, 1))
                    .unwrap();

                let cotangent = if brain {
                    Tensor::from_slice(&[Bf16::from_bits(encode(f64::from(seed_value), true))])
                        .unwrap()
                } else {
                    Tensor::from_slice(&[F16::from_bits(encode(f64::from(seed_value), false))])
                        .unwrap()
                }
                .reshape(&[])
                .unwrap();

                output
                    .backward_with(BackwardOptions::new().with_seed(cotangent))
                    .unwrap();

                let expected: Vec<_> = values
                    .iter()
                    .map(|&value| seed_value / (saved_std * 2.0) * (value - mean))
                    .collect();
                let reference = super::super::packed(&expected, &[3], brain, false);
                let actual = encoded(&input.grad().unwrap());

                assert_eq!(
                    compare_power(&[actual], std::slice::from_ref(&reference), brain).status(),
                    CheckStatus::Pass
                );

                for (wrong, count) in [
                    (
                        values
                            .iter()
                            .map(|&value| seed_value / (unrounded_std * 2.0) * (value - mean))
                            .collect::<Vec<_>>(),
                        &mut saved_output_faults,
                    ),
                    (
                        values
                            .iter()
                            .map(|&value| {
                                half(seed_value / half(saved_std * 2.0, brain), brain)
                                    * half(value - half(mean, brain), brain)
                            })
                            .collect::<Vec<_>>(),
                        &mut staged_gradient_faults,
                    ),
                ] {
                    let fault = super::super::packed(&wrong, &[3], brain, false);
                    if fault != reference {
                        *count += 1;
                        assert_eq!(
                            compare_power(&[fault], std::slice::from_ref(&reference), brain)
                                .status(),
                            CheckStatus::Fail
                        );
                    }
                }
            }
        }

        assert!(
            saved_output_faults > 0,
            "saved std precision must distinguish a fault"
        );
        assert!(
            staged_gradient_faults > 0,
            "intermediate half rounding must distinguish a fault"
        );
    }
}
