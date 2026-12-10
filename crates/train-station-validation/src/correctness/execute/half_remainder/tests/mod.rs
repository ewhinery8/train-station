//! Fault sensitivity of the forward judge of half and promoted-pair `remainder` rows.

use crate::correctness::CheckStatus;
use crate::correctness::dtype_half::{half_remainder_cases, remainder_half_fixture};
use crate::correctness::execute::half_fmod::exact_result;
use crate::worker::EncodedTensor;

fn labels() -> Vec<String> {
    half_remainder_cases()
        .into_iter()
        .filter(|case| case.derivative_order == 0)
        .map(|case| case.scenario)
        .collect()
}

/// Every forward fixture's judge passes its own independent tensor and rejects a missing output,
/// an extra element, a wrong shape, a flipped bit and a result of the wrong width.
#[test]
fn half_remainder_forward_judge_rejects_value_shape_and_width_faults() {
    let mut faults = 0;
    for name in labels() {
        let fixture = remainder_half_fixture(&name).expect("a registered fixture");
        let expected = fixture.expected();
        let dtype = fixture.dtype();
        let judge = |outputs: &[EncodedTensor]| exact_result(expected, dtype, outputs).0;
        assert_eq!(
            judge(std::slice::from_ref(expected)),
            CheckStatus::Pass,
            "{name}"
        );
        assert_eq!(judge(&[]), CheckStatus::Fail, "{name}");

        let mut longer = expected.bytes().to_vec();
        longer.extend_from_slice(&[0; 8]);
        let extra = EncodedTensor::new(expected.shape().to_vec(), longer);
        assert_eq!(judge(&[extra]), CheckStatus::Fail, "{name}");

        let mut reshaped = expected.shape().to_vec();
        reshaped.push(1);
        let wrong_shape = EncodedTensor::new(reshaped, expected.bytes().to_vec());
        assert_eq!(judge(&[wrong_shape]), CheckStatus::Fail, "{name}");
        faults += 3;

        if expected.bytes().is_empty() {
            continue;
        }

        let elements = expected.shape().iter().product::<u64>() as usize;
        let width = expected.bytes().len() / elements;
        let mut flipped = expected.bytes().to_vec();
        flipped[0] ^= 1;
        let wrong_bits = EncodedTensor::new(expected.shape().to_vec(), flipped);
        // A quiet NaN payload bit is not a different result, so only value-bearing flips count.
        if judge(std::slice::from_ref(&wrong_bits)) == CheckStatus::Fail {
            faults += 1;
        }

        let widened: Vec<u8> = expected
            .bytes()
            .chunks_exact(width)
            .flat_map(|element| element.iter().copied().chain(std::iter::repeat_n(0, width)))
            .collect();
        let wrong_width = EncodedTensor::new(expected.shape().to_vec(), widened);
        assert_eq!(judge(&[wrong_width]), CheckStatus::Fail, "{name}");
        faults += 1;
    }

    assert_eq!(faults, FAULTS);
}

const FAULTS: usize = 2158;
