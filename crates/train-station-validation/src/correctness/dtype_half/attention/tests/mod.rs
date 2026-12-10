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
fn attention_opmath_forward_seeded_vjp_and_faults() {
    for brain in [false, true] {
        for scenario in scenarios(brain) {
            let imported = scenario
                .fixture
                .import_tracked(ProtocolLimits::DEFAULT)
                .unwrap();
            let output = CandidateRegistry::seed()
                .unwrap()
                .invoke(CandidateCall {
                    name: "scaled_dot_product_attention",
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
                let gradient = leaf.as_ref().unwrap().grad().unwrap();
                assert_eq!(gradient.dtype().name(), if brain { "bf16" } else { "f16" });
                assert_eq!(
                    compare(&scenario, &[encoded(&gradient)], Some(slot)).status(),
                    CheckStatus::Pass,
                    "{} slot {slot}",
                    scenario.name
                );
            }

            if scenario.name.ends_with("_tail") {
                for slot in [None, Some(0), Some(1), Some(2)] {
                    let expected = slot.map_or(&scenario.output, |slot| &scenario.gradients[slot]);
                    let mut bytes = expected.bytes().to_vec();
                    bytes[..2].copy_from_slice(&super::super::encode(100.0, brain).to_le_bytes());

                    assert_eq!(
                        compare(
                            &scenario,
                            &[EncodedTensor::new(expected.shape().to_vec(), bytes)],
                            slot
                        )
                        .status(),
                        CheckStatus::Fail
                    );
                }
            }
        }
    }
}
