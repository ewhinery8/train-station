use crate::dtype::Bool;
use crate::tensor::Tensor;

#[test]
fn nan_is_true_and_integers_are_false() {
    let flags = Tensor::from_slice(&[1.0f32, f32::NAN, f32::INFINITY])
        .unwrap()
        .isnan()
        .unwrap()
        .to_vec::<Bool>()
        .unwrap();
    assert_eq!(flags, vec![Bool(0), Bool(1), Bool(0)]);

    let integers = Tensor::from_slice(&[1i64])
        .unwrap()
        .isnan()
        .unwrap()
        .to_vec::<Bool>()
        .unwrap();
    assert_eq!(integers, vec![Bool(0)]);
}
