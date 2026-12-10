use crate::correctness::CheckStatus;
use crate::correctness::dtype_half::quotient::gradient_scenarios;
use crate::correctness::execute::half_fmod::{gradient_native, gradient_oracle, gradient_state};
use crate::correctness::execute::helpers::SplitOutcome;
use crate::worker::{EncodedTensor, GradSlot};

fn outcome(grads: Vec<GradSlot>) -> SplitOutcome {
    SplitOutcome {
        outputs: Vec::new(),
        grads,
        paths: Vec::new(),
    }
}

/// Every judge passes the present positive zeros and rejects an absent edge, a spurious
/// unrequested gradient, a negative zero, a wrong-length gradient and a wrong shape.
#[test]
fn div_trunc_gradient_judges_reject_absent_spurious_signed_and_malformed_gradients() {
    let mut faults = 0;
    for row in gradient_scenarios() {
        for vjp in row.vjps() {
            for demand in (1..=3u8).filter(|demand| demand & !row.gradient_slots() == 0) {
                let pair = std::array::from_fn::<_, 2, _>(|slot| {
                    if demand & (1 << slot) == 0 {
                        &None
                    } else {
                        [&vjp.dividend, &vjp.divisor][slot]
                    }
                });
                let honest = || {
                    outcome(
                        pair.map(|cotangent| match cotangent {
                            Some(cotangent) => GradSlot::Defined(cotangent.expected.clone()),
                            None => GradSlot::Unused,
                        })
                        .to_vec(),
                    )
                };

                let actual = honest();
                assert_eq!(gradient_state(&actual, Some(pair)).0, CheckStatus::Pass);
                assert_eq!(gradient_oracle(&actual, Some(pair)).0, CheckStatus::Pass);
                assert_eq!(
                    gradient_native(&actual, &honest(), Some(pair)).0,
                    CheckStatus::Pass
                );

                for slot in 0..2 {
                    let mut fault = honest();
                    let Some(cotangent) = pair[slot] else {
                        fault.grads[slot] =
                            GradSlot::Defined(EncodedTensor::new(Vec::new(), vec![0; 4]));
                        assert_eq!(gradient_state(&fault, Some(pair)).0, CheckStatus::Fail);
                        faults += 1;
                        continue;
                    };
                    fault.grads[slot] = GradSlot::Unused;
                    assert_eq!(gradient_state(&fault, Some(pair)).0, CheckStatus::Fail);
                    assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);
                    faults += 2;

                    let expected = &cotangent.expected;
                    let mut longer = expected.bytes().to_vec();
                    longer.extend_from_slice(&[0; 8]);
                    fault.grads[slot] =
                        GradSlot::Defined(EncodedTensor::new(expected.shape().to_vec(), longer));
                    assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);

                    let mut reshaped = expected.shape().to_vec();
                    reshaped.push(1);
                    fault.grads[slot] =
                        GradSlot::Defined(EncodedTensor::new(reshaped, expected.bytes().to_vec()));
                    assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);
                    faults += 2;

                    if !expected.bytes().is_empty() {
                        let width = expected.bytes().len()
                            / expected.shape().iter().product::<u64>() as usize;
                        let mut signed = expected.bytes().to_vec();
                        for element in signed.chunks_exact_mut(width) {
                            element[width - 1] |= 0x80;
                        }
                        fault.grads[slot] = GradSlot::Defined(EncodedTensor::new(
                            expected.shape().to_vec(),
                            signed,
                        ));
                        assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);
                        faults += 1;
                    }
                }
            }
        }
    }

    assert_eq!(faults, FAULTS);
}

const FAULTS: usize = 11928;
