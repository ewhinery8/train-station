//! Unit tests of the F32 truncating fmod: values, zero divisor (NaN), in-place, VJP.

use super::super::Fmod;
use crate::operation::{FailureBehavior, FusionBarrier, Operation};
use crate::tensor::Tensor;

#[test]
fn fmod_truncates_toward_zero_with_dividend_sign() {
    let left = Tensor::from_slice(&[-3.0f32, -2.0, -1.0, 1.0, 2.0, 3.0]).unwrap();
    let right = Tensor::from_slice(&[2.0f32; 6]).unwrap();
    let out = left.fmod(&right).unwrap();
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        vec![-1.0, -0.0, -1.0, 1.0, 0.0, 1.0]
    );

    let mixed = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0]).unwrap();
    let neg = Tensor::from_slice(&[-1.5f32; 5]).unwrap();
    assert_eq!(
        mixed.fmod(&neg).unwrap().to_vec::<f32>().unwrap(),
        vec![1.0, 0.5, 0.0, 1.0, 0.5]
    );
}

#[test]
fn fmod_empty_axis_broadcasts_to_zero_without_inspecting_divisors() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::zeros(&[1, 3]).unwrap();

    let out = left.fmod(&right).unwrap();

    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn fmod_zero_divisor_is_nan_as_fmod() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 0.0, f32::INFINITY]).unwrap();
    let right = Tensor::from_slice(&[1.0f32, 0.0, -0.0, 0.0, 0.0]).unwrap();

    let out = left.fmod(&right).unwrap().to_vec::<f32>().unwrap();

    assert_eq!(out[0], 0.0);
    assert!(out[1..].iter().all(|value| value.is_nan()));
}

#[test]
fn fmod_inplace_by_zero_publishes_nan() {
    let mut target = Tensor::from_iter([1.0f32, 2.0, 3.0], &[3]).unwrap();
    let other = Tensor::from_iter([1.0f32, 0.0, 1.0], &[3]).unwrap();

    target.fmod_(&other).unwrap();

    let out = target.to_vec::<f32>().unwrap();
    assert_eq!(out[0], 0.0);
    assert!(out[1].is_nan());
    assert_eq!(out[2], 0.0);
}

#[test]
fn fmod_divisor_cotangent_at_zero_is_ieee() {
    let left = Tensor::from_slice(&[5.0f32, -5.0, 0.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[0.0f32, 0.0, 0.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.fmod(&right)
        .unwrap()
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::from_slice(&[1.0f32, 1.0, 1.0]).unwrap()),
            ..Default::default()
        })
        .unwrap();

    // `-g * trunc(x / 0)`: minus infinity, plus infinity, NaN.
    let grad = right.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(grad[0], f32::NEG_INFINITY);
    assert_eq!(grad[1], f32::INFINITY);
    assert!(grad[2].is_nan());

    assert_eq!(
        left.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0, 1.0]
    );
}

#[test]
fn fmod_vjp_uses_trunc_not_reconstructed_quotient() {
    let left = Tensor::from_slice(&[-0.5f32, 0.5, -2.0, 6.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[2.0f32, 2.0, 3.0, 0.3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = [1.0f32, 1.0, -1.5, 1.0];

    left.fmod(&right)
        .unwrap()
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::from_slice(&seed).unwrap()),
            ..Default::default()
        })
        .unwrap();

    let dividends = [-0.5f32, 0.5, -2.0, 6.0];
    let divisors = [2.0f32, 2.0, 3.0, 0.3];
    let actual = right.grad().unwrap().to_vec::<f32>().unwrap();

    for index in 0..4 {
        let dividend = dividends[index];
        let divisor = divisors[index];
        let reconstructed = (dividend - (dividend % divisor)) / divisor;
        let trunc_q = (dividend / divisor).trunc();

        if index != 1 {
            assert_ne!(
                reconstructed.to_bits(),
                trunc_q.to_bits(),
                "fixture {index} must expose reconstruction loss"
            );
        }

        let expected = (-seed[index]) * trunc_q;
        assert_eq!(actual[index].to_bits(), expected.to_bits());
    }

    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), seed.to_vec());
}

#[test]
fn fmod_vjp_away_from_quotient_jumps() {
    let left = Tensor::from_slice(&[5.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[3.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.fmod(&right)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [1.0]);
    assert_eq!(right.grad().unwrap().to_vec::<f32>().unwrap(), [-1.0]);
}

#[test]
fn fmod_stays_a_fusion_barrier_for_the_integer_zero_divisor() {
    assert_eq!(Fmod::FAILURE, FailureBehavior::ContentFallible);
    assert_eq!(
        FusionBarrier::from_contracts(
            crate::operation::EffectSet::PURE,
            FailureBehavior::ContentFallible
        ),
        FusionBarrier::ContentFailure
    );
}
