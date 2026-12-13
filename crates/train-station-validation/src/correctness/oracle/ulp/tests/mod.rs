use super::{SignedZeroRule, float_class, ulp_distance};
use crate::correctness::oracle::types::FloatClass;

#[test]
fn adjacent_floats_are_one_ulp() {
    let first = 1.0f32;
    let second = f32::from_bits(first.to_bits() + 1);

    assert_eq!(ulp_distance(first, second, SignedZeroRule::Exact), Some(1));
}

#[test]
fn nan_payload_ignored() {
    let first = f32::from_bits(0x7fc0_0001);
    let second = f32::from_bits(0x7fc0_00ff);

    assert_eq!(float_class(first), FloatClass::Nan);
    assert_eq!(ulp_distance(first, second, SignedZeroRule::Exact), Some(0));
}

#[test]
fn signed_zero_exact_mismatch() {
    assert_eq!(ulp_distance(0.0, -0.0, SignedZeroRule::Exact), None);
    assert_eq!(ulp_distance(0.0, -0.0, SignedZeroRule::Ignore), Some(0));
}
