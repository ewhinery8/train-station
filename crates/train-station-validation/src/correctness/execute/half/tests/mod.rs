use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
use crate::worker::EncodedTensor;
#[test]
fn real_half_gate_rejects_codec_rounding_accumulator_and_gradient_faults() {
    let expected = EncodedTensor::new(vec![3], vec![0, 0x3c, 0, 0x80, 0x01, 0x04]);
    assert_eq!(
        compare_values(
            std::slice::from_ref(&expected),
            std::slice::from_ref(&expected),
            ComparisonPolicy::I64
        )
        .status(),
        CheckStatus::Pass
    );

    for (position, mask) in [(0, 1), (1, 4), (3, 0x80), (4, 1)] {
        let mut bytes = expected.bytes().to_vec();
        bytes[position] ^= mask;
        let fault = EncodedTensor::new(vec![3], bytes);
        assert_eq!(
            compare_values(
                &[fault],
                std::slice::from_ref(&expected),
                ComparisonPolicy::I64
            )
            .status(),
            CheckStatus::Fail
        );
    }
}
