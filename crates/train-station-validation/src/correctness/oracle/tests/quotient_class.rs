//! The forward oracle of `div` scores the F32 quotient classes: overflow to a signed
//! infinity, underflow to a signed zero or a subnormal, and the zero and infinite operands.

use super::super::score::score_forward;
use super::super::types::OracleStatus;

const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

fn status(left: &[f32], right: &[f32], candidate: &[f32]) -> OracleStatus {
    let shapes = vec![vec![left.len()], vec![right.len()]];
    let inputs = vec![left.to_vec(), right.to_vec()];
    score_forward("div", &inputs, &shapes, &[], candidate, None).status()
}

fn quotient(left: &[f32], right: &[f32]) -> Vec<f32> {
    left.iter()
        .zip(right)
        .map(|(dividend, divisor)| dividend / divisor)
        .collect()
}

#[test]
fn overflow_is_a_signed_infinity() {
    let left = [f32::MAX, -f32::MAX, 1.0e30, 1.0, 6.0];
    let right = [0.5, 0.5, -1.0e-30, 1.0e-45, 3.0];
    let truth = quotient(&left, &right);

    assert_eq!(truth, [INF, -INF, -INF, INF, 2.0]);
    assert_eq!(status(&left, &right, &truth), OracleStatus::Pass);

    for plant in [
        [f32::MAX, -INF, -INF, INF, 2.0],
        [INF, INF, -INF, INF, 2.0],
        [INF, -INF, f32::MIN, INF, 2.0],
        [INF, -INF, -INF, NAN, 2.0],
    ] {
        assert_eq!(
            status(&left, &right, &plant),
            OracleStatus::Fail,
            "{plant:?}"
        );
    }
}

#[test]
fn underflow_keeps_the_subnormal_value_and_the_sign_of_zero() {
    let left = [f32::MIN_POSITIVE, 1.0e-45, 1.0, -1.0e-45];
    let right = [2.0, 2.0, f32::MAX, 4.0];
    let truth = quotient(&left, &right);

    assert_eq!(status(&left, &right, &truth), OracleStatus::Pass);
    assert!(truth[3] == 0.0 && truth[3].is_sign_negative());

    let mut flushed = truth.clone();
    flushed[0] = 0.0;
    assert_eq!(status(&left, &right, &flushed), OracleStatus::Fail);

    let mut unsigned = truth.clone();
    unsigned[3] = 0.0;
    assert_eq!(status(&left, &right, &unsigned), OracleStatus::Fail);

    let mut rounded_up = truth;
    rounded_up[1] = f32::from_bits(1);
    assert_eq!(status(&left, &right, &rounded_up), OracleStatus::Fail);
}

#[test]
fn zero_and_infinite_operands_give_the_ieee_class() {
    let left = [INF, -INF, 1.0, 0.0, -0.0, 1.0, -1.0, INF, NAN];
    let right = [INF, INF, INF, -INF, 0.0, -0.0, 0.0, 0.0, 0.0];
    let truth = quotient(&left, &right);

    assert!(truth[0].is_nan() && truth[1].is_nan() && truth[4].is_nan() && truth[8].is_nan());
    assert_eq!(status(&left, &right, &truth), OracleStatus::Pass);

    for (lane, wrong) in [
        (0, 1.0),
        (1, INF),
        (2, 1.0),
        (3, 0.0),
        (5, INF),
        (6, INF),
        (7, -INF),
    ] {
        let mut plant = truth.clone();
        plant[lane] = wrong;
        assert_eq!(
            status(&left, &right, &plant),
            OracleStatus::Fail,
            "lane {lane}"
        );
    }
}
