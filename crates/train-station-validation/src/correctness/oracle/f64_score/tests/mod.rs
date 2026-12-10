//! Tests for the wide (F64) forward and VJP scoring helpers.

use super::{DoubleDouble, NonFinite, OracleStatus, Target, narrow_ok, score_targets};
fn wide_bytes(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn thin_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn exact_targets_reject_an_f32_rounded_result() {
    let x = 1.0 + 2.0f64.powi(-40);
    let targets = [Target::Bits(x.to_bits())];
    assert_eq!(
        score_targets(&targets, &wide_bytes(&[x]), false).status,
        OracleStatus::Pass
    );

    let collapsed = f64::from(x as f32);
    let verdict = score_targets(&targets, &wide_bytes(&[collapsed]), false);
    assert_eq!(verdict.status, OracleStatus::Fail);
    assert!(verdict.max_ulp > 0);

    // One ulp off is a failure too.
    let off = f64::from_bits(x.to_bits() + 1);
    assert_eq!(
        score_targets(&targets, &wide_bytes(&[off]), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn nan_targets_accept_any_nan_and_signed_zero_is_exact() {
    let targets = [
        Target::Bits(f64::NAN.to_bits()),
        Target::Bits((-0.0f64).to_bits()),
    ];
    let ok = wide_bytes(&[f64::from_bits(0x7ff0_0000_0000_0001), -0.0]);
    assert_eq!(
        score_targets(&targets, &ok, false).status,
        OracleStatus::Pass
    );
    let wrong = wide_bytes(&[f64::NAN, 0.0]);
    assert_eq!(
        score_targets(&targets, &wrong, false).status,
        OracleStatus::Fail
    );
}

#[test]
fn bounded_targets_reject_f32_accumulation() {
    // A sum of one million 1e-9 terms onto 1.0 is far from the F32-accumulated value.
    let mut exact = DoubleDouble::from_f64(1.0);

    for _ in 0..1_000_000 {
        exact = exact.add_f64(1e-9);
    }

    let target = Target::Bounded {
        exact,
        abs_sum: 1.001,
        depth: train_station::canonical_sum_depth_f64(1_000_001),
        f32_depth: 0,
    };

    let good = exact.value();
    assert_eq!(
        score_targets(&[target], &wide_bytes(&[good]), false).status,
        OracleStatus::Pass
    );

    let mut f32_sum = 1.0f32;
    for _ in 0..1_000_000 {
        f32_sum += 1e-9f32;
    }

    assert_eq!(
        score_targets(&[target], &wide_bytes(&[f64::from(f32_sum)]), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn narrowing_is_nearest_even_with_overflow_and_zero_signs() {
    // Halfway between 1.0 and next_up(1.0): ties to even (1.0).
    let tie = 1.0 + 2.0f64.powi(-24);
    assert!(narrow_ok(tie, 1.0));
    assert!(!narrow_ok(tie, 1.0f32.next_up()));

    // Just above the tie rounds up; truncation would give 1.0.
    let above = 1.0 + 2.0f64.powi(-24) + 2.0f64.powi(-40);
    assert!(narrow_ok(above, 1.0f32.next_up()));
    assert!(!narrow_ok(above, 1.0));

    // Overflow.
    assert!(narrow_ok(1.0e300, f32::INFINITY));
    assert!(narrow_ok(-1.0e300, f32::NEG_INFINITY));
    assert!(narrow_ok(f64::from(f32::MAX), f32::MAX));
    assert!(narrow_ok(
        f64::from(f32::MAX) + 2.0f64.powi(103),
        f32::INFINITY
    ));
    assert!(narrow_ok(
        f64::from(f32::MAX) + 2.0f64.powi(103) - 2.0f64.powi(77),
        f32::MAX
    ));

    // Underflow keeps the sign.
    assert!(narrow_ok(1.0e-300, 0.0));
    assert!(narrow_ok(-1.0e-300, -0.0));
    assert!(!narrow_ok(-1.0e-300, 0.0));
    assert!(narrow_ok(-0.0, -0.0));

    // Subnormal ties.
    let min = f64::from(f32::from_bits(1));
    assert!(narrow_ok(min * 0.5, 0.0));
    assert!(narrow_ok(min * 1.5, f32::from_bits(2)));
    assert!(narrow_ok(f64::NAN, f32::NAN));

    let verdict = score_targets(&[Target::Narrow(tie)], &thin_bytes(&[1.0]), true);
    assert_eq!(verdict.status, OracleStatus::Pass);
}

#[test]
fn class_targets_and_length_mismatch() {
    let targets = [Target::Class(NonFinite::NegInf)];
    assert_eq!(
        score_targets(&targets, &wide_bytes(&[f64::NEG_INFINITY]), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&targets, &wide_bytes(&[f64::INFINITY]), false).status,
        OracleStatus::Fail
    );
    assert_eq!(
        score_targets(&targets, &[0u8; 4], false).status,
        OracleStatus::Fail
    );
}
