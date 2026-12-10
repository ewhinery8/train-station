pub(super) mod numeric;

use crate::dtype::Bool;
use crate::tensor::Tensor;

#[test]
fn logical_not_flips_canonical_bytes() {
    let input = Tensor::from_bool_slice(&[true, false, true]).unwrap();
    let out = input.logical_not().unwrap();
    assert_eq!(out.to_vec::<Bool>().unwrap(), [Bool(0), Bool(1), Bool(0)]);

    let empty = Tensor::from_iter(core::iter::empty::<Bool>(), &[0]).unwrap();
    assert!(
        empty
            .logical_not()
            .unwrap()
            .to_vec::<Bool>()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn ordering_compares_and_nan() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, f32::NAN]).unwrap();
    let right = Tensor::from_slice(&[2.0f32, 2.0, 0.0]).unwrap();
    assert_eq!(
        left.lt(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(0)]
    );
    assert_eq!(
        left.le(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(1), Bool(0)]
    );
    assert_eq!(
        left.gt(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(0), Bool(0)]
    );
    assert_eq!(
        left.ge(&right).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1), Bool(0)]
    );
}
