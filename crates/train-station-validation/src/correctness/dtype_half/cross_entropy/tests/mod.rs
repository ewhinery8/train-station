pub(super) mod runtime;

use super::*;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, ProtocolLimits};
use train_station::{BackwardOptions, Bf16, F16, Tensor};

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&dim| dim as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

#[test]
fn cross_entropy_half_forward_seeded_vjp_target_dtype_and_faults() {
    for brain in [false, true] {
        for scenario in scenarios(brain) {
            let probability = scenario.name.contains("_form_probability_weight_");
            assert_eq!(
                scenario.fixture.bases()[1].dtype(),
                if probability {
                    if brain { "bf16" } else { "f16" }
                } else {
                    "i64"
                }
            );

            let imported = scenario
                .fixture
                .import_tracked(ProtocolLimits::DEFAULT)
                .unwrap();
            assert_eq!(imported.leaves[1].is_some(), probability);

            let output = CandidateRegistry::seed()
                .unwrap()
                .invoke(CandidateCall {
                    name: "cross_entropy",
                    version: "1.0.0",
                    attributes: &scenario.attributes,
                    inputs: &imported.inputs,
                })
                .unwrap();
            assert_eq!(
                compare(&scenario, &[encoded(&output[0])], None).status(),
                CheckStatus::Pass,
                "{}",
                scenario.name
            );

            let seed = if brain {
                Tensor::from_slice(
                    &scenario
                        .seed
                        .iter()
                        .map(|&value| Bf16::from_f32(value))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            } else {
                Tensor::from_slice(
                    &scenario
                        .seed
                        .iter()
                        .map(|&value| F16::from_f32(value))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            }
            .reshape(output[0].shape())
            .unwrap();
            output[0]
                .backward_with(BackwardOptions::new().with_seed(seed))
                .unwrap();

            for (slot, leaf) in imported.leaves.iter().enumerate() {
                let Some(leaf) = leaf else {
                    continue;
                };
                let gradient = leaf.grad().unwrap();
                assert_eq!(gradient.dtype().name(), if brain { "bf16" } else { "f16" });
                assert_eq!(
                    compare(&scenario, &[encoded(&gradient)], Some(slot)).status(),
                    CheckStatus::Pass,
                    "{} slot {slot}",
                    scenario.name
                );
            }

            if scenario.name.ends_with("_tail") {
                for slot in [None, Some(0)] {
                    let expected =
                        slot.map_or(&scenario.output, |index| &scenario.gradients[index]);
                    let mut bytes = expected.bytes().to_vec();
                    bytes[..2].copy_from_slice(&encode(100.0, brain).to_le_bytes());
                    let fault = EncodedTensor::new(expected.shape().to_vec(), bytes);
                    assert_eq!(
                        compare(&scenario, &[fault], slot).status(),
                        CheckStatus::Fail
                    );
                }
            }

            if probability {
                for slot in [None, Some(0), Some(1), Some(2)] {
                    let expected = slot.map_or(&scenario.output, |slot| &scenario.gradients[slot]);
                    let mut bytes = expected.bytes().to_vec();
                    bytes[..2].copy_from_slice(&encode(100.0, brain).to_le_bytes());
                    let fault = EncodedTensor::new(expected.shape().to_vec(), bytes);
                    assert_eq!(
                        compare(&scenario, &[fault], slot).status(),
                        CheckStatus::Fail
                    );
                }
            }
        }
    }
}
