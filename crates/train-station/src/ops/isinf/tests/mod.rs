use crate::dtype::Bool;
use crate::tensor::Tensor;

#[test]
fn infinities_are_true_and_bool_is_false() {
    let flags = Tensor::from_slice(&[f32::INFINITY, f32::NEG_INFINITY, 0.0])
        .unwrap()
        .isinf()
        .unwrap()
        .to_vec::<Bool>()
        .unwrap();
    assert_eq!(flags, vec![Bool(1), Bool(1), Bool(0)]);

    let booleans = Tensor::from_slice(&[Bool(1)])
        .unwrap()
        .isinf()
        .unwrap()
        .to_vec::<Bool>()
        .unwrap();
    assert_eq!(booleans, vec![Bool(0)]);
}
