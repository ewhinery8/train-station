use super::{SHAPES, scenarios};
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor};

#[test]
fn matrix_holds_both_widths_and_every_view() {
    let all = scenarios();
    assert_eq!(all.len(), 2 * SHAPES.len());
    let names: std::collections::HashSet<_> = all.iter().map(|s| s.name.clone()).collect();
    assert_eq!(names.len(), all.len());
}

#[test]
fn forward_matches_the_library_bit_for_bit() {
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

        // A copy is exact: the bytes equal the independent expectation, NaN included.
        assert_eq!(actual.bytes(), scenario.output.bytes(), "{}", scenario.name);
        assert_eq!(actual.shape(), scenario.output.shape(), "{}", scenario.name);
    }
}
