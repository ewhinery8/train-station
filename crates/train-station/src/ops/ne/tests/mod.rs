use crate::Bool;
use crate::dtype::{Bf16, F16};
use crate::tensor::Tensor;

#[test]
fn half_ne_is_ieee_exact_and_bool() {
    let left = [0.0f32, -0.0, f32::NAN, f32::INFINITY, 1.5];
    let right = [-0.0f32, 0.0, f32::NAN, f32::INFINITY, 2.5];
    let expected = [Bool(0), Bool(0), Bool(1), Bool(0), Bool(1)];
    let first = Tensor::from_iter(left.map(F16::from_f32), &[5]).unwrap();
    let second = Tensor::from_iter(right.map(F16::from_f32), &[5]).unwrap();
    let out = first.ne(&second).unwrap();
    assert_eq!(out.dtype().identity(), crate::BOOL_DTYPE.identity());
    assert_eq!(out.to_vec::<Bool>().unwrap(), expected);

    let first = Tensor::from_iter(left.map(Bf16::from_f32), &[5]).unwrap();
    let second = Tensor::from_iter(right.map(Bf16::from_f32), &[5]).unwrap();
    assert_eq!(
        first.ne(&second).unwrap().to_vec::<Bool>().unwrap(),
        expected
    );
}

#[test]
fn half_ne_mixed_half_pairs_keep_the_f32_comparison() {
    let half = Tensor::from_iter([1.0f32, 2.0].map(F16::from_f32), &[2]).unwrap();
    let brain = Tensor::from_iter([1.0f32, 3.0].map(Bf16::from_f32), &[2]).unwrap();
    assert_eq!(
        half.ne(&brain).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1)]
    );

    let integer = Tensor::from_slice(&[1i32, 3]).unwrap();
    assert_eq!(
        half.ne(&integer).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1)]
    );
}

#[test]
fn half_ne_is_the_inverse_of_eq_on_broadcast_and_empty_shapes() {
    let left = Tensor::from_iter(
        [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].map(F16::from_f32),
        &[2, 3],
    )
    .unwrap();
    let right = Tensor::from_iter([1.0f32, 20.0, 3.0].map(F16::from_f32), &[3]).unwrap();

    let different = left.ne(&right).unwrap();
    assert_eq!(different.shape(), &[2, 3]);

    let same = left.eq(&right).unwrap();
    let inverse: Vec<_> = same
        .to_vec::<Bool>()
        .unwrap()
        .into_iter()
        .map(|value| Bool(1 - value.0))
        .collect();
    assert_eq!(different.to_vec::<Bool>().unwrap(), inverse);

    let empty = Tensor::from_iter(std::iter::empty::<Bf16>(), &[0, 3]).unwrap();
    let ones = Tensor::from_iter([1.0f32; 3].map(Bf16::from_f32), &[1, 3]).unwrap();
    let out = empty.ne(&ones).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert!(out.to_vec::<Bool>().unwrap().is_empty());
}
