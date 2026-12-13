//! Half output precision, independent seeded derivatives, checker faults and native parity.

use train_station::{BackwardOptions, Bf16, F16, Tensor};

use super::super::{Scenario, compare_power, encode, scenarios};
use crate::correctness::CheckStatus;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, ProtocolLimits};

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn half(values: &[f32], shape: &[usize], brain: bool) -> Tensor {
    let tensor = if brain {
        Tensor::from_slice(
            &values
                .iter()
                .map(|&value| Bf16::from_bits(encode(f64::from(value), brain)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    } else {
        Tensor::from_slice(
            &values
                .iter()
                .map(|&value| F16::from_bits(encode(f64::from(value), brain)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };

    tensor.reshape(shape).unwrap()
}

fn judge(scenario: &Scenario, outputs: &[EncodedTensor], gradients: &[EncodedTensor]) {
    assert_eq!(
        compare_power(
            outputs,
            std::slice::from_ref(&scenario.output),
            scenario.brain
        )
        .status(),
        CheckStatus::Pass,
        "{} forward",
        scenario.name
    );

    let compared = compare_power(gradients, &scenario.gradients, scenario.brain);
    assert_eq!(
        compared.status(),
        CheckStatus::Pass,
        "{} derivative: {:?}; first stored-half mismatches {:?}; scalar-source witnesses {:?}",
        scenario.name,
        compared.reason(),
        gradients
            .iter()
            .zip(&scenario.gradients)
            .flat_map(|(actual, expected)| {
                actual
                    .bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(expected.bytes().as_chunks::<2>().0.iter())
                    .enumerate()
                    .filter(|(_, (actual, expected))| actual != expected)
                    .take(8)
                    .map(|(index, (actual, expected))| {
                        (
                            index,
                            u16::from_le_bytes(*actual),
                            u16::from_le_bytes(*expected),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>(),
        epilogue_witnesses(scenario)
    );
}

/// Exact scalar-source staging candidates for the first three non-last-dimension columns.
/// This diagnostic does not participate in acceptance or change the canonical oracle.
fn epilogue_witnesses(scenario: &Scenario) -> Vec<(f32, u16, u16)> {
    let shape = scenario.output.shape();
    if !scenario.name.contains("log_softmax")
        || shape.len() != 2
        || scenario.attributes != 0i64.to_le_bytes()
    {
        return Vec::new();
    }

    let words = scenario.output.bytes().as_chunks::<2>().0;
    (0..shape[1].min(3) as usize)
        .map(|column| {
            let mut total = 0.0f32;

            for row in 0..shape[0] as usize {
                total += scenario.seed[row * shape[1] as usize + column];
            }

            let saved =
                super::super::decode(u16::from_le_bytes(words[column]), scenario.brain) as f32;
            let exponential = saved.exp();
            let seed = scenario.seed[column];

            (
                exponential,
                encode(f64::from(seed - exponential * total), scenario.brain),
                encode(
                    f64::from((-exponential).mul_add(total, seed)),
                    scenario.brain,
                ),
            )
        })
        .collect()
}

#[test]
fn half_softmax_rows_and_nonuniform_seeded_vjps_match_independent_oracle() {
    let registry = CandidateRegistry::seed().unwrap();

    for family in ["softmax", "log_softmax"] {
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

            let shape: Vec<_> = scenario
                .output
                .shape()
                .iter()
                .map(|&extent| extent as usize)
                .collect();
            assert_eq!(scenario.seed.len(), shape.iter().product::<usize>());

            outputs[0]
                .backward_with(BackwardOptions::new().with_seed(half(
                    &scenario.seed,
                    &shape,
                    scenario.brain,
                )))
                .unwrap();

            let gradients: Vec<_> = imported
                .leaves
                .iter()
                .map(|leaf| encoded(&leaf.as_ref().unwrap().grad().unwrap()))
                .collect();

            judge(
                &scenario,
                &outputs.iter().map(encoded).collect::<Vec<_>>(),
                &gradients,
            );
        }
    }
}

#[test]
fn half_softmax_checker_rejects_forward_and_gradient_faults_in_every_cell() {
    for family in ["softmax", "log_softmax"] {
        let rows: Vec<_> = scenarios(family)
            .into_iter()
            .filter(|scenario| {
                scenario.name
                    == format!(
                        "half_{}_{family}_rows",
                        if scenario.brain { "bf16" } else { "f16" }
                    )
            })
            .collect();
        assert_eq!(rows.len(), 2);

        for scenario in rows {
            for expected in [
                std::slice::from_ref(&scenario.output),
                scenario.gradients.as_slice(),
            ] {
                let mut bytes = expected[0].bytes().to_vec();
                bytes[1] ^= 0x40;
                let fault = EncodedTensor::new(expected[0].shape().to_vec(), bytes);

                assert_eq!(
                    compare_power(&[fault], expected, scenario.brain).status(),
                    CheckStatus::Fail
                );
            }
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_softmax_native_forward_and_nonuniform_seeded_vjps_match_oracle() {
    use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome, probe_native_case};

    for family in ["softmax", "log_softmax"] {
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
                panic!("native softmax missing checked outcome");
            };

            let gradients: Vec<_> = grads
                .into_iter()
                .map(|slot| {
                    let GradSlot::Defined(tensor) = slot else {
                        panic!("native softmax missing gradient");
                    };
                    tensor
                })
                .collect();

            assert_eq!(
                compare_power(
                    &outputs,
                    std::slice::from_ref(&scenario.output),
                    scenario.brain
                )
                .status(),
                CheckStatus::Pass,
                "{} forward",
                scenario.name
            );

            let compared = if family == "log_softmax" {
                super::super::softmax_reference::compare_native(&scenario, &gradients)
            } else {
                compare_power(&gradients, &scenario.gradients, scenario.brain)
            };

            assert_eq!(
                compared.status(),
                CheckStatus::Pass,
                "{} native derivative: {:?}",
                scenario.name,
                compared.reason()
            );
        }
    }
}
