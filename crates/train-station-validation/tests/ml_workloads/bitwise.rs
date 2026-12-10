//! The candidate's worker-count invariance is a bitwise contract: the one-worker and
//! four-worker packs of a row must carry identical bits. The numerical budgets judge parity
//! and accuracy; an unequal result that stays inside them (one ulp, `+0` against `-0`, a NaN
//! payload) is still an invariance failure, so this check is separate from `budget::judge`.

/// The first position where `narrow` and `wide` differ in bits, as a failure text, or `None`
/// when the packs are bit for bit identical. A length difference is a failure as well.
pub fn first_difference(name: &str, narrow: &[f32], wide: &[f32]) -> Option<String> {
    if narrow.len() != wide.len() {
        return Some(format!(
            "{name}: worker packs differ in length ({} against {})",
            narrow.len(),
            wide.len()
        ));
    }
    let index = narrow
        .iter()
        .zip(wide)
        .position(|(left, right)| left.to_bits() != right.to_bits())?;
    let unequal = narrow
        .iter()
        .zip(wide)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    Some(format!(
        "{name}: worker bits differ at value {index} ({:#010x} against {:#010x}), {unequal} of {} values unequal",
        narrow[index].to_bits(),
        wide[index].to_bits(),
        narrow.len()
    ))
}

#[test]
fn identical_bits_pass_including_signed_zero_and_nan_payloads() {
    let pack = [
        0.0,
        -0.0,
        1.5,
        f32::NAN,
        f32::INFINITY,
        f32::MIN_POSITIVE / 2.0,
    ];
    assert_eq!(first_difference("same", &pack, &pack.clone()), None);
    assert_eq!(first_difference("empty", &[], &[]), None);
}

#[test]
fn an_in_budget_unequal_bit_is_rejected() {
    let narrow = [1.0_f32, 2.0, 3.0];
    let mut wide = narrow;
    wide[1] = f32::from_bits(wide[1].to_bits() + 1); // one ulp: far inside any budget
    let failure = first_difference("one_ulp", &narrow, &wide).expect("one ulp must fail");
    assert!(failure.contains("value 1"), "{failure}");
    assert!(failure.contains("1 of 3"), "{failure}");
}

#[test]
fn signed_zero_and_nan_payload_differences_are_rejected() {
    // `-0.0 == 0.0` and NaN payloads are invisible to a value comparison.
    assert_eq!(0.0_f32, -0.0_f32);
    assert!(first_difference("zero", &[1.0, 0.0], &[1.0, -0.0]).is_some());
    let other_nan = f32::from_bits(f32::NAN.to_bits() ^ 1);
    assert!(other_nan.is_nan());
    assert!(first_difference("nan", &[f32::NAN], &[other_nan]).is_some());
}

#[test]
fn a_length_difference_and_a_last_value_difference_are_rejected() {
    assert!(first_difference("short", &[1.0, 2.0], &[1.0]).is_some());
    let failure = first_difference("tail", &[1.0, 2.0, 3.0], &[1.0, 2.0, 4.0]).unwrap();
    assert!(failure.contains("value 2"), "{failure}");
}
