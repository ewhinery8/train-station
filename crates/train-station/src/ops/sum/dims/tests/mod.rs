//! Dimension sums against the full sum bit for bit, empty rows and zero-sized outputs.

use crate::ops::shared::reduction::ReduceOptions;
use crate::tensor::Tensor;

#[test]
fn dim_sum_matches_full_sum_bits() {
    let values: Vec<f32> = (0..128).map(|index| (index as f32) * 0.25 - 8.0).collect();
    let input = Tensor::from_slice(&values).unwrap();
    let full = input.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits();

    let along = input
        .sum_dims(&ReduceOptions::new([-1isize], false))
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
        .to_bits();
    assert_eq!(along, full);
    assert_eq!(input.sum().unwrap().shape(), &[] as &[usize]);
}

#[test]
fn empty_rows_are_zero_and_zero_outputs_succeed() {
    let summed = Tensor::zeros(&[0, 3])
        .unwrap()
        .sum_dims(&ReduceOptions::new([0isize], false))
        .unwrap();
    assert_eq!(summed.shape(), &[3]);
    assert_eq!(summed.to_vec::<f32>().unwrap(), vec![0.0, 0.0, 0.0]);

    let none = Tensor::zeros(&[2, 0])
        .unwrap()
        .sum_dims(&ReduceOptions::new([0isize], false))
        .unwrap();
    assert_eq!(none.shape(), &[0]);
    assert_eq!(none.numel(), 0);
}
