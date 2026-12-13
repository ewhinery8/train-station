use crate::dtype::Bool;
use crate::tensor::Tensor;

#[test]
fn tail_nan_fails_all_and_integral_inputs_are_finite() {
    let mut values = vec![1.0f32; 17];
    values[16] = f32::NAN;

    let flags = Tensor::from_slice(&values).unwrap().isfinite().unwrap();
    let bytes = flags.to_vec::<Bool>().unwrap();
    assert!(bytes[..16].iter().all(|byte| byte.0 == 1));
    assert_eq!(bytes[16].0, 0);

    let reduced = flags.all().unwrap().to_vec::<Bool>().unwrap();
    assert_eq!(reduced, vec![Bool(0)]);

    let integers = Tensor::from_slice(&[0i64, -4, i64::MAX])
        .unwrap()
        .isfinite()
        .unwrap()
        .to_vec::<Bool>()
        .unwrap();
    assert_eq!(integers, vec![Bool(1), Bool(1), Bool(1)]);

    let booleans = Tensor::from_slice(&[Bool(0), Bool(1)])
        .unwrap()
        .isfinite()
        .unwrap()
        .to_vec::<Bool>()
        .unwrap();
    assert_eq!(booleans, vec![Bool(1), Bool(1)]);
}

#[test]
fn tracked_classification_has_no_gradient_edge() {
    let input = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let out = input.isfinite().unwrap();
    assert!(out.retain_grad().is_err());
}
