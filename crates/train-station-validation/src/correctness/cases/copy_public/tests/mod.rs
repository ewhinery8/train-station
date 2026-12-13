use super::{DIFFERENTIABLE, DTYPES, FAMILY, cases, scenarios};
use crate::contract::{CopyValidation, ValidationOperation};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn public_copy_covers_all_dtype_pairs_edges_and_source_gradients() {
    let scenarios = scenarios();
    assert_eq!(DTYPES.len(), 17);

    for &dtype in DTYPES {
        for layout in [
            "empty",
            "singleton",
            "edges",
            "offset",
            "transposed",
            "broadcast",
            "zero_stride",
        ] {
            assert!(scenarios.iter().any(|scenario| scenario.source == dtype
                && scenario.target == dtype
                && scenario.layout == layout
                && !scenario.gradient));
        }
        for &target in DTYPES {
            assert!(scenarios.iter().any(|scenario| scenario.source == dtype
                && scenario.target == target
                && scenario.layout == "broadcast"
                && !scenario.gradient));
        }
    }

    for &source in DIFFERENTIABLE {
        for &target in DIFFERENTIABLE {
            assert!(scenarios.iter().any(|scenario| scenario.source == source
                && scenario.target == target
                && scenario.layout == "broadcast"
                && scenario.gradient));
        }
    }

    for case in cases() {
        assert_eq!(case.family, FAMILY);
        case.fixture.encode().unwrap();
    }
}

#[test]
fn public_copy_oracle_rejects_value_shape_width_and_gradient_routing_faults() {
    for scenario in scenarios() {
        let expected = scenario.expected();
        assert!(judge_outputs(std::slice::from_ref(&expected), &expected));
        let mut bytes = expected.bytes().to_vec();
        if let Some(first) = bytes.first_mut() {
            *first ^= 1;
            assert!(
                !judge_outputs(
                    &[EncodedTensor::new(expected.shape().to_vec(), bytes)],
                    &expected
                ),
                "{}",
                scenario.name
            );
            assert!(!judge_outputs(
                &[EncodedTensor::new(
                    expected.shape().to_vec(),
                    expected.bytes()[..expected.bytes().len() - 1].to_vec()
                )],
                &expected
            ));
        }

        assert!(!judge_outputs(
            &[EncodedTensor::new(vec![999], expected.bytes().to_vec())],
            &expected
        ));

        if scenario.gradient {
            let gradients = scenario.expected_grads();
            assert!(judge_grads(&gradients, &gradients));
            assert!(!judge_grads(
                &[gradients[1].clone(), GradSlot::Unused],
                &gradients
            ));

            let GradSlot::Defined(gradient) = &gradients[1] else {
                unreachable!()
            };
            let mut bytes = gradient.bytes().to_vec();
            bytes[0] ^= 1;

            assert!(!judge_grads(
                &[
                    GradSlot::Unused,
                    GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), bytes))
                ],
                &gradients
            ));
        }
    }
}

#[test]
fn public_copy_runs_candidate_against_independent_physical_byte_expectations() {
    for scenario in scenarios()
        .into_iter()
        .filter(|scenario| !scenario.gradient)
    {
        let inputs = scenario.fixture().import().unwrap();
        let outputs = CopyValidation::candidate(&(), &inputs).unwrap();
        let bytes = crate::worker::process::encode_tensor_bytes(&outputs[0]).unwrap();
        assert_eq!(bytes, scenario.expected().bytes(), "{}", scenario.name);
    }
}

#[test]
fn half_cotangents_use_the_existing_f32_wire_form() {
    for scenario in scenarios()
        .into_iter()
        .filter(|scenario| scenario.gradient && matches!(scenario.target, "f16" | "bf16"))
    {
        let seed = scenario.seed();
        let count = seed.shape().iter().product::<u64>() as usize;
        assert_eq!(seed.bytes().len(), count * 4);

        let values: Vec<_> = seed
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let expected: Vec<_> = [1.0f32, 2.0, 3.0, -1.0, 0.5, -2.0]
            .into_iter()
            .cycle()
            .take(count)
            .collect();
        assert_eq!(values, expected, "{}", scenario.name);
    }
}
