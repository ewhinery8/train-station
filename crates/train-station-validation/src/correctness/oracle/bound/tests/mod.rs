use super::{F32_UNIT_ROUNDOFF, bound_ratio, gamma_d, sequential_depth};
use crate::correctness::oracle::types::OracleStatus;

#[test]
fn gamma_small_depth() {
    let gamma = gamma_d(1).unwrap();
    assert!((gamma - F32_UNIT_ROUNDOFF / (1.0 - F32_UNIT_ROUNDOFF)).abs() < 1e-20);
}

#[test]
fn zero_exact_sum_passes() {
    let (status, ratio) = bound_ratio(0.0, 0.0, 0.0, 0.0, sequential_depth(0));
    assert_eq!(status, OracleStatus::Pass);
    assert_eq!(ratio, Some(0.0));
}

#[test]
fn canonical_bound_covers_cancellation_and_large_n() {
    let mut cancel = Vec::with_capacity(4096);

    for _ in 0..2048 {
        cancel.push(1.0e6);
        cancel.push(-1.0e6);
    }

    cancel[0] += 1.0;
    assert_sum_bound(&cancel);

    let n = 1usize << 24;
    let mut large = Vec::with_capacity(n);

    for index in 0..n {
        large.push(if index % 2 == 0 { 0.5 } else { -0.25 });
    }

    assert_sum_bound(&large);

    let empty = train_station::Tensor::zeros(&[0]).unwrap().sum().unwrap();
    assert_eq!(empty.to_vec::<f32>().unwrap()[0].to_bits(), 0);
}

fn assert_sum_bound(values: &[f32]) {
    let mut oracle = 0.0f64;
    let mut abs_sum = 0.0f64;

    for value in values {
        oracle += f64::from(*value);
        abs_sum += f64::from(*value).abs();
    }

    let got = train_station::Tensor::from_slice(values)
        .unwrap()
        .sum()
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];

    let (status, _) = bound_ratio(
        f64::from(got),
        oracle,
        0.0,
        abs_sum,
        train_station::canonical_sum_depth(values.len()),
    );
    assert_eq!(status, OracleStatus::Pass);
}

#[test]
fn matching_infinities_pass_and_mismatched_fail() {
    let (status, ratio) = bound_ratio(f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 0.0, 0);
    assert_eq!(status, OracleStatus::Pass);
    assert_eq!(ratio, Some(0.0));

    let (status, _) = bound_ratio(f64::INFINITY, 0.0, 0.0, 1.0, 1);
    assert_eq!(status, OracleStatus::Fail);
}

#[test]
fn reversed_large_error_fails() {
    let abs_sum = 10.0;
    let depth = sequential_depth(10);
    let (status, _) = bound_ratio(100.0, 0.0, 0.0, abs_sum, depth);
    assert_eq!(status, OracleStatus::Fail);
}
