use super::*;

fn wide(values: &[f64]) -> EncodedTensor {
    EncodedTensor::new(
        vec![values.len() as u64],
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

#[test]
fn exact_policy_rejects_one_ulp_and_signed_zero_but_accepts_nan_positions() {
    let one = 1.0f64;
    let next = f64::from_bits(one.to_bits() + 1);
    let cmp = |a: &[f64], b: &[f64], policy| {
        compare_wide_values(&[wide(a)], &[wide(b)], policy, false).status
    };

    assert_eq!(cmp(&[one], &[one], WidePolicy::EXACT), CheckStatus::Pass);
    assert_eq!(cmp(&[next], &[one], WidePolicy::EXACT), CheckStatus::Fail);
    assert_eq!(cmp(&[0.0], &[-0.0], WidePolicy::EXACT), CheckStatus::Fail);
    assert_eq!(
        cmp(
            &[f64::NAN, f64::INFINITY],
            &[f64::from_bits(0x7ff8_0000_0000_0007), f64::INFINITY],
            WidePolicy::EXACT
        ),
        CheckStatus::Pass
    );
    assert_eq!(
        cmp(
            &[f64::NAN],
            &[f64::from_bits(0x7ff8_0000_0000_0007)],
            WidePolicy::EXACT_PAYLOAD
        ),
        CheckStatus::Fail
    );
    assert_eq!(
        cmp(&[f64::INFINITY], &[f64::NEG_INFINITY], WidePolicy::EXACT),
        CheckStatus::Fail
    );
    assert_eq!(
        cmp(&[f64::NAN], &[1.0], WidePolicy::EXACT),
        CheckStatus::Fail
    );
}

#[test]
fn reduction_policy_allows_a_few_ulp_but_not_f32_error() {
    let base = 123.456f64;
    let close = base * (1.0 + 1.0e-15);
    let far = f64::from(base as f32);
    let cmp = |a: f64| {
        compare_wide_values(
            &[wide(&[a])],
            &[wide(&[base])],
            WidePolicy::REDUCTION,
            false,
        )
        .status
    };

    assert_eq!(cmp(close), CheckStatus::Pass);
    assert_eq!(cmp(far), CheckStatus::Fail);
}
