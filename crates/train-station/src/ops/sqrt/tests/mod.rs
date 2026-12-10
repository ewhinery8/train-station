use crate::tensor::Tensor;
#[test]
fn sqrt_neg_zero_is_neg_zero() {
    let out = Tensor::from_slice(&[-0.0f32])
        .unwrap()
        .sqrt()
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(out[0].to_bits(), (-0.0f32).to_bits());
}
