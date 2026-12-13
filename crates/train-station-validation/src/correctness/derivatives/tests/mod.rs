use super::{
    encoded_f32, finite_difference_accepts, unused_is_distinct_from_zero, vjp_broadcast_sum,
};
use crate::correctness::{ComparisonPolicy, compare_grads, compare_values};
use crate::worker::GradSlot;

#[test]
fn omitted_broadcast_sum_vjp_is_rejected() {
    let gy = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let gy_shape = [2usize, 3];
    let left_shape = [2usize, 1];
    let correct = vjp_broadcast_sum(&gy, &gy_shape, &left_shape);
    let wrong = gy[..2].to_vec();
    assert_ne!(correct, wrong);

    let correct_t = encoded_f32(vec![2, 1], &correct);
    let wrong_t = encoded_f32(vec![2, 1], &wrong);
    let outcome = compare_values(&[wrong_t], &[correct_t], ComparisonPolicy::F32);
    assert_eq!(
        outcome.status(),
        crate::correctness::CheckStatus::Fail,
        "mutation adapters that omit broadcast-sum VJP must fail"
    );
}

#[test]
fn unused_gradient_is_not_numeric_zero() {
    let zero = encoded_f32(vec![2], &[0.0, 0.0]);
    assert!(unused_is_distinct_from_zero(&GradSlot::Unused, &zero));

    let outcome = compare_grads(
        &[GradSlot::Unused],
        &[GradSlot::Defined(zero.clone())],
        ComparisonPolicy::F32,
    );
    assert_eq!(outcome.status(), crate::correctness::CheckStatus::Fail);

    let zeros = compare_grads(
        &[GradSlot::Defined(zero.clone())],
        &[GradSlot::Defined(zero)],
        ComparisonPolicy::F32,
    );
    assert_eq!(zeros.status(), crate::correctness::CheckStatus::Pass);
}

#[test]
fn wrong_transpose_detach_stale_and_zero_unused_fail() {
    let policy = ComparisonPolicy::F32;
    let ident = encoded_f32(vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let transposed = encoded_f32(vec![2, 2], &[1.0, 3.0, 2.0, 4.0]);

    assert_eq!(
        compare_values(std::slice::from_ref(&ident), &[transposed], policy).status(),
        crate::correctness::CheckStatus::Fail
    );

    let live = encoded_f32(vec![2], &[1.0, 2.0]);
    let detached = encoded_f32(vec![2], &[1.0, 2.0]);
    let grads = compare_grads(&[GradSlot::Unused], &[GradSlot::Defined(detached)], policy);
    assert_eq!(grads.status(), crate::correctness::CheckStatus::Fail);

    let stale = encoded_f32(vec![2], &[9.0, 9.0]);
    assert_eq!(
        compare_values(&[stale], std::slice::from_ref(&live), policy).status(),
        crate::correctness::CheckStatus::Fail
    );

    let zero = encoded_f32(vec![2], &[0.0, 0.0]);
    assert_eq!(
        compare_grads(&[GradSlot::Defined(zero)], &[GradSlot::Unused], policy).status(),
        crate::correctness::CheckStatus::Fail
    );
}

#[test]
fn adjacent_finite_difference_scales_must_agree() {
    let analytic = 4.0;
    let step = super::f32_step_scale(1.0, 1.0);

    let mut samples = Vec::new();
    for scale in super::fd_scales() {
        let width = step * scale;
        let plus = (2.0f64 + width).powi(2) as f32;
        let minus = (2.0f64 - width).powi(2) as f32;
        samples.push((width, plus, minus));
    }

    assert!(
        finite_difference_accepts(analytic, &samples, ComparisonPolicy::F32_NUMERICAL).unwrap()
    );

    let bad = [(1.0, 10.0f32, 0.0f32), (2.0, 10.0, 0.0)];
    assert!(!finite_difference_accepts(analytic, &bad, ComparisonPolicy::F32_NUMERICAL).unwrap());
}
