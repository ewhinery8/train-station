pub(super) mod numeric;

use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::tensor::Tensor;

#[test]
fn logical_and_or_broadcast() {
    let left = Tensor::from_iter([Bool(1), Bool(0)], &[2, 1]).unwrap();
    let right = Tensor::from_bool_slice(&[true, false]).unwrap();

    let and = left.logical_and(&right).unwrap();
    assert_eq!(and.shape(), &[2, 2]);
    assert_eq!(
        and.to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(0), Bool(0)]
    );

    let or = left.logical_or(&right).unwrap();
    assert_eq!(
        or.to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(1), Bool(1), Bool(0)]
    );
}

#[test]
fn logical_empty_and_truth_values() {
    let left = Tensor::from_iter(core::iter::empty::<Bool>(), &[0, 3]).unwrap();
    let right = Tensor::from_bool_slice(&[true]).unwrap();

    let out = left.logical_and(&right).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert!(out.to_vec::<Bool>().unwrap().is_empty());

    // Any dtype is a truth value; only a shape mismatch fails.
    let f32 = Tensor::zeros(&[2]).unwrap();
    let mixed = f32
        .logical_and(&Tensor::from_bool_slice(&[true]).unwrap())
        .unwrap();
    assert_eq!(mixed.to_vec::<Bool>().unwrap(), [Bool(0), Bool(0)]);

    let error = match f32.logical_and(&Tensor::zeros(&[3]).unwrap()) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };

    assert_eq!(error.kind(), ErrorKind::Shape);
}
