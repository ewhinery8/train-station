//! Tests for the `pow` exponent-seed class expectations.

use super::{expectation, expectations};
use crate::correctness::oracle::{OracleStatus, score_vjp};

fn score(seed: f32, candidate: f32) -> crate::correctness::oracle::AccuracyReport {
    score_vjp(
        "pow",
        &[vec![2.0], vec![-149.0]],
        &[vec![1], vec![1]],
        &[],
        &[seed],
        &[None, Some(vec![candidate])],
        &[false, true],
    )
}

#[test]
fn exact_panel_class_witness_is_strict_and_nan_payload_independent() {
    for seed in [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
    ] {
        let witness =
            expectation([2.0f32.to_bits(), (-149.0f32).to_bits(), seed.to_bits()]).unwrap();
        assert!(witness.factor_claim().contains("positive finite nonzero"));
        assert_eq!(score(seed, seed).status(), OracleStatus::Pass);
        for candidate in [1.0f32, -1.0] {
            assert_eq!(score(seed, candidate).status(), OracleStatus::Fail);
        }

        if !seed.is_nan() {
            assert_eq!(score(seed, -seed).status(), OracleStatus::Fail);
            assert_eq!(score(seed, f32::NAN).status(), OracleStatus::Fail);
        }
    }
}

#[test]
fn finite_seeds_and_unknown_exceptional_domains_receive_no_witness() {
    assert!(expectation([0x4000_0000, 0xc315_0000, 0x3f80_0000]).is_none());

    for tuple in [
        [0x4000_0000, 0xc316_0000, 0x7f80_0000],
        [0xc000_0000, 0x4000_0000, 0x3f80_0000],
        [0x4180_0000, 0x7f7f_ffff, 0],
        [0, 0x4000_0000, 0],
    ] {
        assert!(expectation(tuple).is_none());
    }

    let report = score_vjp(
        "pow",
        &[vec![2.0], vec![-150.0]],
        &[vec![1], vec![1]],
        &[],
        &[f32::INFINITY],
        &[None, Some(vec![f32::NAN])],
        &[false, true],
    );
    assert_eq!(report.status(), OracleStatus::Inconclusive);

    assert!(
        expectations(
            ("pow", &[vec![2.0], vec![-149.0; 2]], &[vec![1], vec![2]]),
            &[],
            &[f32::INFINITY; 2]
        )
        .is_none()
    );
}

#[test]
fn unchanged_finite_two_ulp_gate_rejects_faults_and_evidence_names_the_witness() {
    let expected = (2.0f64.powi(-149) * std::f64::consts::LN_2) as f32;
    assert_eq!(score(1.0, expected).status(), OracleStatus::Pass);

    assert_eq!(
        score(1.0, f32::from_bits(expected.to_bits() + 3)).status(),
        OracleStatus::Fail
    );

    let evidence = crate::correctness::oracle::declaration_evidence(
        "pow",
        &[vec![2.0], vec![-149.0]],
        &[vec![1], vec![1]],
        &[],
        &[f32::INFINITY],
        &[None, Some(vec![f32::INFINITY])],
    );
    let evidence = String::from_utf8(evidence).unwrap();

    assert!(evidence.contains(super::DECLARATION));
    assert!(evidence.contains("finite_ideal_value_not_claimed=true"));
}
