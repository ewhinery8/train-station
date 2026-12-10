use crate::Bool;
use crate::dtype::{Bf16, F16};
use crate::tensor::Tensor;

#[test]
fn half_ge_is_ieee_ordered_and_bool() {
    let left = [0.0f32, -0.0, f32::NAN, f32::NEG_INFINITY, 1.5, 2.5, 1.0];
    let right = [-0.0f32, 0.0, f32::NAN, f32::INFINITY, 2.5, 1.5, f32::NAN];
    let forward = [
        Bool(1),
        Bool(1),
        Bool(0),
        Bool(0),
        Bool(0),
        Bool(1),
        Bool(0),
    ];
    let backward = [
        Bool(1),
        Bool(1),
        Bool(0),
        Bool(1),
        Bool(1),
        Bool(0),
        Bool(0),
    ];

    let first = Tensor::from_iter(left.map(F16::from_f32), &[7]).unwrap();
    let second = Tensor::from_iter(right.map(F16::from_f32), &[7]).unwrap();
    let out = first.ge(&second).unwrap();
    assert_eq!(out.dtype().identity(), crate::BOOL_DTYPE.identity());
    assert_eq!(out.to_vec::<Bool>().unwrap(), forward);
    assert_eq!(
        second.ge(&first).unwrap().to_vec::<Bool>().unwrap(),
        backward
    );

    let first = Tensor::from_iter(left.map(Bf16::from_f32), &[7]).unwrap();
    let second = Tensor::from_iter(right.map(Bf16::from_f32), &[7]).unwrap();
    assert_eq!(
        first.ge(&second).unwrap().to_vec::<Bool>().unwrap(),
        forward
    );
    assert_eq!(
        second.ge(&first).unwrap().to_vec::<Bool>().unwrap(),
        backward
    );
}

#[test]
fn half_ge_mixed_half_pairs_keep_the_f32_comparison() {
    let half = Tensor::from_iter([1.0f32, 2.0].map(F16::from_f32), &[2]).unwrap();
    let brain = Tensor::from_iter([2.0f32, 2.0].map(Bf16::from_f32), &[2]).unwrap();

    assert_eq!(
        half.ge(&brain).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1)]
    );

    let integer = Tensor::from_slice(&[2i32, 1]).unwrap();
    assert_eq!(
        half.ge(&integer).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1)]
    );
}

#[test]
fn half_ge_broadcast_empty_and_operand_order() {
    let left = Tensor::from_iter(
        [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].map(F16::from_f32),
        &[2, 3],
    )
    .unwrap();
    let right = Tensor::from_iter([2.0f32, 2.0, 2.0].map(F16::from_f32), &[3]).unwrap();

    let greater = left.ge(&right).unwrap();
    assert_eq!(greater.shape(), &[2, 3]);
    assert_eq!(
        greater.to_vec::<Bool>().unwrap(),
        [0, 1, 1, 1, 1, 1].map(Bool)
    );

    let less = right.ge(&left).unwrap();
    assert_eq!(less.to_vec::<Bool>().unwrap(), [1, 1, 0, 0, 0, 0].map(Bool));

    let empty = Tensor::from_iter(std::iter::empty::<Bf16>(), &[0, 3]).unwrap();
    let ones = Tensor::from_iter([1.0f32; 3].map(Bf16::from_f32), &[1, 3]).unwrap();
    let out = empty.ge(&ones).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert!(out.to_vec::<Bool>().unwrap().is_empty());
}
