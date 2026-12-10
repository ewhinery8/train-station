use crate::gradtrack::BackwardOptions;
use crate::tensor::Tensor;

#[test]
fn same_shape_right_gradient_is_negated_seed() {
    let left = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.sub(&right)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[0.0f32]).unwrap()),
            retain: false,
        })
        .unwrap();

    let grad = right.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(grad[0].to_bits(), (-0.0f32).to_bits());
}
