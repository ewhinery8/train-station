//! Single-publication half derivatives, rounding faults and native parity source.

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
    assert_eq!(
        compare_power(gradients, &scenario.gradients, scenario.brain).status(),
        CheckStatus::Pass,
        "{} derivative",
        scenario.name
    );
}

#[test]
fn half_logsumexp_forward_and_nonuniform_vjps_match_independent_oracle() {
    let registry = CandidateRegistry::seed().unwrap();
    for scenario in scenarios("logsumexp") {
        let imported = scenario
            .fixture
            .import_tracked(ProtocolLimits::DEFAULT)
            .unwrap();

        let outputs = registry
            .invoke(CandidateCall {
                name: "logsumexp",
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
        assert_eq!(
            scenario.seed.len(),
            shape.iter().product::<usize>(),
            "{}",
            scenario.name
        );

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

#[test]
fn half_logsumexp_checker_rejects_forward_and_gradient_faults() {
    for scenario in scenarios("logsumexp")
        .into_iter()
        .filter(|scenario| scenario.name.ends_with("rows_keepdimfalse"))
    {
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

#[test]
fn half_logsumexp_nonpower_seed_detects_intermediate_rounding() {
    for brain in [false, true] {
        let rounded =
            |value: f32| super::super::decode(encode(f64::from(value), brain), brain) as f32;
        let mut detected = 0;

        // Unequal logits distinguish intermediate half rounding after the
        // exponential; equal logits alone hide it at the final half store.
        for values in [[0.0f32, 0.0], [0.0, -1.0]] {
            let sum: f32 = values
                .map(|value| f64::from(value).exp() as f32)
                .into_iter()
                .sum();
            let saved = rounded(f64::from(sum).ln() as f32);
            let exponentials = values.map(|value| f64::from(value - saved).exp() as f32);

            for step in 1..=64 {
                let scale = step as f32 * 0.03125;
                let input = half(&values, &[2], brain).requires_grad(true).unwrap();
                input
                    .logsumexp_dim(0, false)
                    .unwrap()
                    .backward_with(BackwardOptions::new().with_seed(half(&[scale], &[], brain)))
                    .unwrap();

                let expected = super::super::packed(
                    &exponentials.map(|exponential| scale * exponential),
                    &[2],
                    brain,
                    false,
                );
                assert_eq!(
                    compare_power(
                        &[encoded(&input.grad().unwrap())],
                        std::slice::from_ref(&expected),
                        brain
                    )
                    .status(),
                    CheckStatus::Pass
                );

                let fault = super::super::packed(
                    &exponentials.map(|exponential| scale * rounded(exponential)),
                    &[2],
                    brain,
                    false,
                );

                if fault != expected {
                    detected += 1;
                    assert_eq!(
                        compare_power(&[fault], std::slice::from_ref(&expected), brain).status(),
                        CheckStatus::Fail
                    );
                }
            }
        }

        assert!(detected > 0);
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_logsumexp_native_forward_and_power_seed_vjps_match_oracle() {
    use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome, probe_native_case};

    for scenario in scenarios("logsumexp") {
        let shape: Vec<_> = scenario
            .output
            .shape()
            .iter()
            .map(|&extent| extent as usize)
            .collect();

        let request = CaseRequest::new(
            &scenario.name,
            ("logsumexp", "1.0.0"),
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
            panic!("native logsumexp missing checked outcome");
        };

        let gradients: Vec<_> = grads
            .into_iter()
            .map(|slot| {
                let GradSlot::Defined(tensor) = slot else {
                    panic!("native logsumexp missing gradient");
                };
                tensor
            })
            .collect();

        judge(&scenario, &outputs, &gradients);
    }
}
