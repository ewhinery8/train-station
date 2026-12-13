//! Tests for the `pow` base-gradient expectation model.

use super::{
    BasePolicy, DECLARATION, base_expectations, declaration_evidence, original_exponent_is_odd,
    pow_base_expectation,
};
use crate::correctness::oracle::{OracleStatus, score_vjp};

#[test]
fn original_float_integer_parity_survives_adjusted_exponent_rounding() {
    for (exponent, odd) in [
        (1.0, true),
        (-3.0, true),
        (16777215.0, true),
        (16777216.0, false),
        (33554432.0, false),
        (9007199254740992.0, false),
        (-9007199254740992.0, false),
        (f32::MAX, false),
        (0.0, false),
        (1.5, false),
        (f32::INFINITY, false),
        (f32::NAN, false),
    ] {
        assert_eq!(original_exponent_is_odd(exponent), odd, "{exponent}");
    }

    for exponent in [
        33554432.0,
        9007199254740992.0,
        -9007199254740992.0,
        f32::MAX,
    ] {
        assert!(
            pow_base_expectation(-1.0, exponent, 1.0)
                .canonical()
                .is_sign_negative()
                == exponent.is_sign_positive()
        );
    }
}

#[test]
fn retained_factor_overflow_is_declared_and_not_ideal_derivative_pass() {
    for (base, seed, negative) in [(2e38, 0.5, false), (-2e38, 0.5, true), (2e38, -0.5, true)] {
        let model = pow_base_expectation(base, 2.0, seed);
        assert!(model.canonical().is_finite());
        assert!(model.declared().is_infinite());
        assert_eq!(model.declared().is_sign_negative(), negative);
        assert_eq!(model.policy(), Some(BasePolicy::FloatFactorClass));
        assert_ne!(model.declared_bits(), model.canonical_bits());
    }

    let low = pow_base_expectation(f32::from_bits(0x7eff_ffff), 2.0, 0.5);
    let high = pow_base_expectation(f32::from_bits(0x7f00_0000), 2.0, 0.5);

    assert_eq!(low.policy(), None);
    assert!(low.declared().is_finite());
    assert_eq!(high.policy(), Some(BasePolicy::FloatFactorClass));
    assert!(high.canonical().is_finite());
}

#[test]
fn finite_factor_wide_product_recovers_rounded_zero_and_subnormals() {
    for (exponent, seed, rounded) in [
        (-149.0, 0.25, 0x8000_0013),
        (-149.0, f32::MAX, 0xb814_ffff),
        (-160.0, f32::MAX, 0xb29f_ffff),
    ] {
        let model = pow_base_expectation(2.0, exponent, seed);
        assert_eq!(model.policy(), None);
        assert_eq!(model.declared_bits(), rounded);
        assert_eq!(model.declared_bits(), model.canonical_bits());
    }
    let ordinary = pow_base_expectation(2.0, 3.0, 0.5);
    assert_eq!(ordinary.declared(), 6.0);
    assert_eq!(ordinary.policy(), None);
}

#[test]
fn zero_exponent_identity_and_nonfinite_seed_classes_are_explicit() {
    for base in [
        0.0,
        -0.0,
        2.0,
        -2.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        for seed in [0.0, -0.0, 1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(pow_base_expectation(base, 0.0, seed).declared_bits(), 0);
            let identity = pow_base_expectation(base, 1.0, seed).declared() as f32;
            assert!(identity.to_bits() == seed.to_bits() || identity.is_nan() && seed.is_nan());
        }
    }

    assert!(
        pow_base_expectation(-0.0, 2.0, 1.0)
            .declared()
            .is_sign_negative()
    );
    assert!(
        pow_base_expectation(f32::NEG_INFINITY, 2.0, 1.0)
            .declared()
            .is_sign_negative()
    );
    assert_eq!(
        pow_base_expectation(0.0, 0.5, 0.0).policy(),
        Some(BasePolicy::FloatFactorClass)
    );
    assert!(pow_base_expectation(0.0, 0.5, 0.0).declared().is_nan());
}

fn score(
    base: f32,
    exponent: f32,
    seed: f32,
    candidate: f32,
) -> crate::correctness::oracle::AccuracyReport {
    score_vjp(
        "pow_scalar",
        &[vec![base]],
        &[vec![1]],
        &exponent.to_le_bytes(),
        &[seed],
        &[Some(vec![candidate])],
        &[true],
    )
}

#[test]
fn tagged_policy_scoring_is_strict_and_canonical_is_disclosed() {
    let pass = score(2e38, 2.0, 0.5, f32::INFINITY);
    assert_eq!(pass.status(), OracleStatus::Pass);
    assert_eq!(pass.exactness(), DECLARATION);

    for candidate in [2e38, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(
            score(2e38, 2.0, 0.5, candidate).status(),
            OracleStatus::Fail
        );
    }

    assert_eq!(score(2.0, 0.0, f32::NAN, 0.0).status(), OracleStatus::Pass);
    assert_eq!(score(2.0, 0.0, 1.0, -0.0).status(), OracleStatus::Fail);
    assert_eq!(score(0.0, 0.5, 0.0, f32::NAN).status(), OracleStatus::Pass);
    assert_eq!(
        score(0.0, 0.5, 0.0, f32::INFINITY).status(),
        OracleStatus::Fail
    );
    assert_eq!(
        score(2.0, 3.0, 0.5, f32::from_bits(6.0f32.to_bits() + 3)).status(),
        OracleStatus::Fail
    );

    let evidence = declaration_evidence(
        "pow_scalar",
        &[vec![2e38]],
        &[vec![1]],
        &2.0f32.to_le_bytes(),
        &[0.5],
        &[Some(vec![f32::INFINITY])],
    );
    let evidence = String::from_utf8(evidence).unwrap();

    assert!(
        evidence.contains("canonical_f64=")
            && evidence.contains("canonical_rn=")
            && evidence.contains("declared_rn=7f800000")
    );
}

#[test]
fn an_untagged_nonfinite_lane_remains_inconclusive() {
    assert_eq!(
        score(-2.0, 0.5, 1.0, f32::NAN).status(),
        OracleStatus::Inconclusive
    );
    assert!(
        base_expectations(
            "pow",
            &[vec![2.0], vec![2.0; 2]],
            &[vec![1], vec![2]],
            &[],
            &[1.0; 2]
        )
        .is_none()
    );
}
