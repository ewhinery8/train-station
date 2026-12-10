use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::tensor::Tensor;

#[test]
fn eq_broadcasts_and_encodes_bool() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let right = Tensor::from_slice(&[1.0f32, 20.0, 3.0]).unwrap();

    let out = left.eq(&right).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(out.dtype().identity(), crate::BOOL_DTYPE.identity());
    assert_eq!(
        out.to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(1), Bool(0), Bool(0), Bool(0)]
    );
}

#[test]
fn eq_empty_axis_broadcasts_to_zero() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::ones(&[1, 3]).unwrap();

    let out = left.eq(&right).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<Bool>().unwrap().is_empty());
}

#[test]
fn eq_nan_is_false_including_nan_nan() {
    let left = Tensor::from_slice(&[f32::NAN, 1.0, f32::NAN]).unwrap();
    let right = Tensor::from_slice(&[f32::NAN, 1.0, 0.0]).unwrap();
    assert_eq!(
        left.eq(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1), Bool(0)]
    );
    assert_eq!(
        left.ne(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(1)]
    );
}

#[test]
fn compare_shape_mismatch_errors() {
    let left = Tensor::zeros(&[2, 3]).unwrap();
    let right = Tensor::zeros(&[4]).unwrap();
    let error = match left.eq(&right) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn tracked_compare_is_detached_bool() {
    let left = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[1.0f32, 3.0]).unwrap();
    let out = left.eq(&right).unwrap();
    assert!(out.retain_grad().is_err());
    assert_eq!(out.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);
}

#[test]
fn signed_zero_compares_equal() {
    let left = Tensor::from_slice(&[0.0f32]).unwrap();
    let right = Tensor::from_slice(&[-0.0f32]).unwrap();
    assert_eq!(
        left.eq(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1)]
    );
}

#[test]
fn half_eq_is_ieee_exact_and_bool() {
    use crate::dtype::{Bf16, F16};

    let left = [0.0f32, -0.0, f32::NAN, f32::INFINITY, 1.5];
    let right = [-0.0f32, 0.0, f32::NAN, f32::INFINITY, 2.5];
    let expected = [Bool(1), Bool(1), Bool(0), Bool(1), Bool(0)];
    let first = Tensor::from_iter(left.map(F16::from_f32), &[5]).unwrap();
    let second = Tensor::from_iter(right.map(F16::from_f32), &[5]).unwrap();

    let out = first.eq(&second).unwrap();
    assert_eq!(out.dtype().identity(), crate::BOOL_DTYPE.identity());
    assert_eq!(out.to_vec::<Bool>().unwrap(), expected);

    let first = Tensor::from_iter(left.map(Bf16::from_f32), &[5]).unwrap();
    let second = Tensor::from_iter(right.map(Bf16::from_f32), &[5]).unwrap();
    assert_eq!(
        first.eq(&second).unwrap().to_vec::<Bool>().unwrap(),
        expected
    );
}

#[test]
fn half_eq_mixed_half_pairs_keep_the_f32_comparison() {
    use crate::dtype::{Bf16, F16};
    let half = Tensor::from_iter([1.0f32, 2.0].map(F16::from_f32), &[2]).unwrap();
    let brain = Tensor::from_iter([1.0f32, 3.0].map(Bf16::from_f32), &[2]).unwrap();
    assert_eq!(
        half.eq(&brain).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0)]
    );
    let integer = Tensor::from_slice(&[1i32, 3]).unwrap();
    assert_eq!(
        half.eq(&integer).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0)]
    );
}
