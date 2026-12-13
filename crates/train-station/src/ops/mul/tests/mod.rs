use crate::error::ErrorKind;
use crate::tensor::Tensor;

#[test]
fn mul_broadcasts_trailing_dim() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let right = Tensor::from_slice(&[10.0f32, 20.0, 30.0]).unwrap();

    let out = left.mul(&right).unwrap();

    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        vec![10.0, 40.0, 90.0, 40.0, 100.0, 180.0]
    );
}

#[test]
fn mul_shape_mismatch_errors() {
    let left = Tensor::zeros(&[2, 3]).unwrap();
    let right = Tensor::zeros(&[4]).unwrap();

    let error = match left.mul(&right) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };

    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn mul_empty_axis_broadcasts_to_zero() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::ones(&[1, 3]).unwrap();

    let out = left.mul(&right).unwrap();

    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}
