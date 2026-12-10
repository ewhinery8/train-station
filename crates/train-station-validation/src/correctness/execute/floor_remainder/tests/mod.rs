use super::{exact, gradient_native, gradient_oracle, gradient_state};
use crate::correctness::CheckStatus;
use crate::correctness::dtype_half::floor_remainder::div_floor::scenarios;
use crate::correctness::execute::helpers::SplitOutcome;
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn div_floor_executable_judges_reject_forward_and_gradient_state_faults() {
    let mut faults = 0;

    for fixture in scenarios() {
        let expected = &fixture.expected;
        assert_eq!(
            exact(expected, fixture.dtype, std::slice::from_ref(expected)).0,
            CheckStatus::Pass
        );
        assert_eq!(exact(expected, fixture.dtype, &[]).0, CheckStatus::Fail);

        let mut wrong_shape = expected.shape().to_vec();
        wrong_shape.push(1);
        let malformed = EncodedTensor::new(wrong_shape, expected.bytes().to_vec());
        assert_eq!(
            exact(expected, fixture.dtype, &[malformed]).0,
            CheckStatus::Fail
        );
        faults += 2;

        for vjp in &fixture.vjps {
            for demand in 1..=3 {
                let pair = [&vjp.dividend, &vjp.divisor];
                let pair = std::array::from_fn::<_, 2, _>(|slot| {
                    if demand & (1 << slot) == 0 {
                        &None
                    } else {
                        pair[slot]
                    }
                });
                let honest = || SplitOutcome {
                    outputs: Vec::new(),
                    grads: pair
                        .map(|cotangent| match cotangent {
                            Some(cotangent) => GradSlot::Defined(cotangent.expected.clone()),
                            None => GradSlot::Unused,
                        })
                        .to_vec(),
                    paths: Vec::new(),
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
                    if let Some(cotangent) = pair[slot] {
                        fault.grads[slot] = GradSlot::Unused;
                        assert_eq!(gradient_state(&fault, Some(pair)).0, CheckStatus::Fail);
                        assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);
                        assert_eq!(
                            gradient_native(&fault, &honest(), Some(pair)).0,
                            CheckStatus::Fail
                        );

                        let mut bytes = cotangent.expected.bytes().to_vec();
                        bytes.extend_from_slice(&[0; 8]);
                        fault.grads[slot] = GradSlot::Defined(EncodedTensor::new(
                            cotangent.expected.shape().to_vec(),
                            bytes,
                        ));
                        assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);
                        faults += 4;

                        if !cotangent.expected.bytes().is_empty() {
                            let mut bytes = cotangent.expected.bytes().to_vec();
                            let width = if cotangent.dtype == "f64" { 8 } else { 4 };
                            bytes[width - 1] = 0x80;
                            fault.grads[slot] = GradSlot::Defined(EncodedTensor::new(
                                cotangent.expected.shape().to_vec(),
                                bytes,
                            ));
                            assert_eq!(gradient_oracle(&fault, Some(pair)).0, CheckStatus::Fail);
                            faults += 1;
                        }
                    } else {
                        fault.grads[slot] =
                            GradSlot::Defined(EncodedTensor::new(vec![], vec![0; 4]));
                        assert_eq!(gradient_state(&fault, Some(pair)).0, CheckStatus::Fail);
                        faults += 1;
                    }
                }
            }
        }
    }

    assert_eq!(faults, 4048);
}
