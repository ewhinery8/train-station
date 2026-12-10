use super::{
    detects_dropped_fma, detects_one_ulp_fault, detects_reversed_reduction, order_bits_differ,
    perturb_one_ulp,
};
use crate::correctness::oracle::bound::bound_ratio;
use crate::correctness::oracle::types::OracleStatus;
use crate::correctness::oracle::{score_forward, score_vjp};

#[test]
fn planted_one_ulp_is_detected() {
    assert!(detects_one_ulp_fault(1.0));
    assert!(detects_one_ulp_fault(-2.5));
}

fn offset_ulps(value: f32, ulps: u32) -> f32 {
    f32::from_bits(value.to_bits() + ulps)
}

/// The forward gate allows 1 ULP; `score_forward` selects it, not the test.
#[test]
fn forward_gate_accepts_one_ulp_and_rejects_two() {
    let truth = 9.0f32;
    let score =
        |candidate: f32| score_forward("square", &[vec![3.0]], &[vec![1]], &[], &[candidate], None);

    let exact = score(truth);
    assert_eq!(exact.status(), OracleStatus::Pass);
    assert_eq!(exact.max_ulp(), Some(0));

    let one = score(perturb_one_ulp(truth));
    assert_eq!(one.status(), OracleStatus::Pass);
    assert_eq!(one.max_ulp(), Some(1));

    let two = score(offset_ulps(truth, 2));
    assert_eq!(two.status(), OracleStatus::Fail);
    assert_eq!(two.max_ulp(), Some(2));
}

/// The elementwise VJP gate allows 2 ULP; `score_vjp` selects it, not the test.
#[test]
fn vjp_gate_accepts_two_ulp_and_rejects_three() {
    let truth = 6.0f32;
    let score = |candidate: f32| {
        score_vjp(
            "square",
            &[vec![3.0]],
            &[vec![1]],
            &[],
            &[1.0],
            &[Some(vec![candidate])],
            &[true],
        )
    };

    for ulps in 0..=2 {
        let report = score(offset_ulps(truth, ulps));
        assert_eq!(report.status(), OracleStatus::Pass, "{ulps} ULP");
        assert_eq!(report.max_ulp(), Some(ulps), "{ulps} ULP");
    }

    let three = score(offset_ulps(truth, 3));
    assert_eq!(three.status(), OracleStatus::Fail);
    assert_eq!(three.max_ulp(), Some(3));
}

#[test]
fn planted_reversed_or_dropped_reduction_is_detected() {
    assert!(detects_reversed_reduction());
    let values = [1.0f32, -1.0, 1e-8];
    let sequential = values.iter().fold(0.0f32, |acc, value| acc + *value);
    let reversed = values.iter().rev().fold(0.0f32, |acc, value| acc + *value);
    assert!(order_bits_differ(sequential, reversed));

    // Mathematical sum is 1e-8; reverse yields 0.0, within γ_{n-1}·Σ|x|.
    let abs_sum: f64 = values.iter().map(|value| (*value as f64).abs()).sum();
    let depth = train_station::canonical_sum_depth(values.len());
    let (status, _) = bound_ratio(reversed as f64, 1e-8, 0.0, abs_sum, depth);

    assert_ne!(
        status,
        OracleStatus::Fail,
        "within-bound reverse must not be labeled a bound-ratio failure"
    );

    let truth = 1.0f32;
    let one_ulp = f32::from_bits(truth.to_bits() + 1);
    let (ulp_status, _) = bound_ratio(
        one_ulp as f64,
        truth as f64,
        0.0,
        1.0e6,
        train_station::canonical_sum_depth(1 << 20),
    );

    assert_ne!(
        ulp_status,
        OracleStatus::Fail,
        "1 ULP is not a bound-ratio failure at this depth"
    );

    let (violating, _) = bound_ratio(1.0, 0.0, 0.0, 1.0, train_station::canonical_sum_depth(1024));
    assert_eq!(violating, OracleStatus::Fail);
}

#[test]
fn planted_dropped_fma_is_detected() {
    assert!(detects_dropped_fma());
}

#[test]
fn logaddexp_cancellation_rejects_above_one_ulp() {
    use crate::correctness::oracle::{OracleStatus, evaluate_forward, score_forward};

    let equal = -std::f32::consts::LN_2;
    let neighbor = -0.69316006f32;

    for value in [equal, neighbor] {
        let inputs = [vec![value], vec![value]];
        let shapes = [vec![1], vec![1]];
        let oracle = evaluate_forward("logaddexp", &inputs, &shapes, &[]).expect("oracle");
        let rounded = oracle.values[0] as f32;

        assert_ne!(rounded, 0.0, "{value}");

        let band = oracle.uncertainty[0];
        let low = (oracle.values[0] - band) as f32;
        let high = (oracle.values[0] + band) as f32;

        assert_eq!(
            low.to_bits(),
            high.to_bits(),
            "uncertainty must name one f32"
        );

        let score =
            |candidate: f32| score_forward("logaddexp", &inputs, &shapes, &[], &[candidate], None);

        let exact = score(rounded);
        assert_eq!(exact.status(), OracleStatus::Pass);
        assert_eq!(exact.max_ulp(), Some(0));

        let one = score(perturb_one_ulp(rounded));
        assert_eq!(
            one.status(),
            OracleStatus::Pass,
            "1 ULP is inside the limit"
        );
        assert_eq!(one.max_ulp(), Some(1));

        let cancelled = value + (-(value - value).abs()).exp().ln_1p();
        let mutant = score(cancelled);
        assert_eq!(mutant.status(), OracleStatus::Fail);
        assert!(mutant.max_ulp().unwrap_or(0) > 1);
    }

    let published = evaluate_forward(
        "logaddexp",
        &[vec![equal], vec![equal]],
        &[vec![1], vec![1]],
        &[],
    )
    .expect("oracle");
    assert_eq!((published.values[0] as f32).to_bits(), 0xb102_e308);

    let toward_zero = f32::from_bits(equal.to_bits() - 1);
    let toward_neg = f32::from_bits(equal.to_bits() + 1);
    let pair = evaluate_forward(
        "logaddexp",
        &[vec![toward_zero], vec![toward_neg]],
        &[vec![1], vec![1]],
        &[],
    )
    .expect("neighbor pair");

    let low = (pair.values[0] - pair.uncertainty[0]) as f32;
    let high = (pair.values[0] + pair.uncertainty[0]) as f32;

    assert_eq!(low.to_bits(), high.to_bits());
    assert_ne!(low, 0.0);
}
