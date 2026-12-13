pub(super) mod accuracy;
pub(super) mod dtype;
pub(super) mod fixtures;

use crate::gradtrack::BackwardOptions;
use crate::tensor::Tensor;

fn bits(value: f32) -> u32 {
    Tensor::from_slice(&[value])
        .unwrap()
        .logaddexp(&Tensor::from_slice(&[value]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
        .to_bits()
}

#[test]
fn empty_axis_with_one_yields_zero() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::ones(&[1, 3]).unwrap();
    let out = left.logaddexp(&right).unwrap();

    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
}

#[test]
fn equal_negative_ln2_does_not_cancel_to_zero() {
    // 160-digit Decimal values of ln(2 exp(x)) = x + ln 2, rounded to f32.
    let value = -std::f32::consts::LN_2;
    assert_eq!(bits(value), 0xb102_e308);
    assert_eq!(bits(-0.69316006f32), 0xb758_082e);
}

#[test]
fn equal_infinities_keep_sign_and_finite_extremes_stay_finite() {
    assert_eq!(bits(f32::INFINITY), f32::INFINITY.to_bits());
    assert_eq!(bits(f32::NEG_INFINITY), f32::NEG_INFINITY.to_bits());

    let huge = Tensor::from_slice(&[100.0f32, -100.0, 1.0e4, -1.0e4]).unwrap();
    let out = huge
        .logaddexp(&Tensor::from_slice(&[100.0f32, -100.0, 0.0, 0.0]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert!(out.iter().all(|value| value.is_finite()));
    assert!((out[0] - (100.0 + 2.0f32.ln())).abs() < 1.0e-3);
}

#[test]
fn equal_finite_inputs_split_the_seed_including_zero() {
    let left = Tensor::from_slice(&[0.0f32, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[-0.0f32, 3.0]).unwrap();

    left.logaddexp(&right)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[1.0f32, 4.0]).unwrap()),
            retain: false,
        })
        .unwrap();

    let gradient = left.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(gradient, vec![0.5, 2.0]);
    assert!(right.grad().is_none());
}

#[test]
fn softplus_and_logit_loss_at_zero_and_extremes() {
    let logits = Tensor::from_slice(&[0.0f32, 100.0, -100.0, 1.0e4, -1.0e4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let zeros = Tensor::zeros(&[5]).unwrap();
    let softplus = logits.logaddexp(&zeros).unwrap();
    let values = softplus.to_vec::<f32>().unwrap();

    assert!((values[0] - 2.0f32.ln()).abs() < 1.0e-5);
    assert!(values[1].is_finite() && values[2].is_finite());

    let target = Tensor::from_slice(&[0.0f32, 1.0, 0.25, 0.0, 1.0]).unwrap();
    let one = Tensor::ones(&[5]).unwrap();
    let positive = logits.logaddexp(&zeros).unwrap();
    let negative = logits.neg().unwrap().logaddexp(&zeros).unwrap();

    let loss = one
        .sub(&target)
        .unwrap()
        .mul(&positive)
        .unwrap()
        .add(&target.mul(&negative).unwrap())
        .unwrap();

    assert!(
        loss.to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| value.is_finite())
    );

    loss.sum().unwrap().backward().unwrap();
    let at_zero = logits.grad().unwrap().to_vec::<f32>().unwrap()[0];
    assert!((at_zero - (0.5 - 0.0)).abs() < 1.0e-5);
}
