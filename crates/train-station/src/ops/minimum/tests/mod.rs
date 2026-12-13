pub(super) mod dtype;

use crate::tensor::Tensor;

#[test]
fn tie_keeps_left_zero() {
    let out = Tensor::from_slice(&[-0.0f32])
        .unwrap()
        .minimum(&Tensor::from_slice(&[0.0f32]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(out[0].to_bits(), (-0.0f32).to_bits());
}
