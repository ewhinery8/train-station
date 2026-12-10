pub(in super::super) mod configuration;
pub(in super::super) mod dtype;

use crate::gradtrack::BackwardOptions;
use crate::tensor::Tensor;

fn pair(left: f32, right: f32) -> f32 {
    Tensor::from_slice(&[left])
        .unwrap()
        .maximum(&Tensor::from_slice(&[right]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
}

#[test]
fn tie_keeps_left_zero_and_nan_is_canonical() {
    assert_eq!(pair(0.0, -0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(pair(-0.0, 0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(pair(f32::NAN, 1.0).to_bits(), 0x7fc0_0000);
    assert_eq!(pair(1.0, f32::NAN).to_bits(), 0x7fc0_0000);

    let empty = Tensor::zeros(&[0, 2])
        .unwrap()
        .maximum(&Tensor::ones(&[1, 2]).unwrap())
        .unwrap();
    assert_eq!(empty.shape(), &[0, 2]);
}

#[test]
fn equal_split_and_inactive_infinity_seed_is_zero() {
    let left = Tensor::from_slice(&[1.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.maximum(&right)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[2.0f32, f32::INFINITY]).unwrap()),
            retain: false,
        })
        .unwrap();

    let left_grad = left.grad().unwrap().to_vec::<f32>().unwrap();
    let right_grad = right.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(left_grad[0], 1.0);
    assert_eq!(right_grad[0], 1.0);
    assert_eq!(left_grad[1].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(right_grad[1].to_bits(), 0);
}
