use super::{SHAPES, scenarios};
use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry};

#[test]
fn matrix_holds_the_shipped_half_and_every_view() {
    let all = scenarios();
    assert_eq!(all.len(), super::HALVES.len() * SHAPES.len());
    let names: std::collections::HashSet<_> = all.iter().map(|s| s.name.clone()).collect();
    assert_eq!(names.len(), all.len());
    assert!(all.iter().all(|s| s.name.starts_with("half_")));
}

#[test]
fn forward_matches_the_library_and_a_flipped_bit_is_caught() {
    let registry = CandidateRegistry::seed().unwrap();
    for scenario in scenarios() {
        let inputs = scenario.fixture.import().unwrap();
        let outputs = registry
            .invoke(CandidateCall {
                name: "copy_host",
                version: "1.0.0",
                attributes: &scenario.attributes,
                inputs: &inputs,
            })
            .unwrap();
        let actual = EncodedTensor::new(
            outputs[0].shape().iter().map(|dim| *dim as u64).collect(),
            encode_tensor_bytes(&outputs[0]).unwrap(),
        );

        let result = compare_values(
            std::slice::from_ref(&actual),
            std::slice::from_ref(&scenario.output),
            ComparisonPolicy::I64,
        );
        assert_eq!(
            result.status(),
            CheckStatus::Pass,
            "{}: {:?}",
            scenario.name,
            result.reason()
        );

        if !actual.bytes().is_empty() {
            let mut bytes = actual.bytes().to_vec();
            let last = bytes.len() - 1;
            bytes[last] ^= 1;
            let mutant = EncodedTensor::new(actual.shape().to_vec(), bytes);
            assert_eq!(
                compare_values(
                    &[mutant],
                    std::slice::from_ref(&scenario.output),
                    ComparisonPolicy::I64
                )
                .status(),
                CheckStatus::Fail,
                "{} fault escaped",
                scenario.name
            );
        }
    }
}
