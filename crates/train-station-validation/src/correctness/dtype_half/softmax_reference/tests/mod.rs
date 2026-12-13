use crate::correctness::CheckStatus;
use crate::correctness::dtype_half::softmax_reference::{compare_native, expected};
use crate::correctness::dtype_half::{decode, encode, scenarios};
use crate::worker::EncodedTensor;

#[test]
fn native_log_softmax_fma_witness_keeps_distinct_exact_half_results() {
    let saved = decode(encode(-3.0f64.ln(), false), false) as f32;
    let probability = saved.exp();
    assert_eq!(encode(f64::from(2.0 - probability * 6.0), false), 688);
    assert_eq!(
        encode(f64::from((-probability).mul_add(6.0, 2.0)), false),
        689
    );
}

#[test]
fn native_log_softmax_staging_keeps_shape_class_sign_and_value_faults_detectable() {
    for scenario in scenarios("log_softmax") {
        let target = expected(&scenario).unwrap();
        assert_eq!(
            compare_native(&scenario, &target).status(),
            CheckStatus::Pass
        );

        if target[0].bytes().is_empty() {
            continue;
        }

        for mask in [0x40, 0x80] {
            let first = u16::from_le_bytes(target[0].bytes()[..2].try_into().unwrap());
            if mask == 0x80 && decode(first, scenario.brain).is_nan() {
                continue;
            }

            let mut bytes = target[0].bytes().to_vec();
            bytes[1] ^= mask;
            let faulty = EncodedTensor::new(target[0].shape().to_vec(), bytes);
            assert_eq!(
                compare_native(&scenario, &[faulty]).status(),
                CheckStatus::Fail,
                "{}",
                scenario.name
            );
        }

        let wrong_shape = EncodedTensor::new(
            vec![target[0].bytes().len() as u64 / 2, 1, 1],
            target[0].bytes().to_vec(),
        );
        assert_eq!(
            compare_native(&scenario, &[wrong_shape]).status(),
            CheckStatus::Fail,
            "{}",
            scenario.name
        );
    }
}
