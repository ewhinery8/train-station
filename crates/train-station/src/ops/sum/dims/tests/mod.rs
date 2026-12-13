//! Dimension sums against the full sum bit for bit, empty rows, zero-sized outputs and
//! separated axes.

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

/// The bits of each output row's full sum: its elements packed in logical order.
fn row_sums(values: &[f32], shape: [usize; 4], reduced: &[usize]) -> Vec<u32> {
    let kept: Vec<usize> = (0..4).filter(|axis| !reduced.contains(axis)).collect();
    let extent = |axes: &[usize]| axes.iter().map(|&axis| shape[axis]).product::<usize>();
    let place = |index: &mut [usize; 4], axes: &[usize], mut linear: usize| {
        for &axis in axes.iter().rev() {
            index[axis] = linear % shape[axis];
            linear /= shape[axis];
        }
    };

    (0..extent(&kept))
        .map(|row| {
            let mut index = [0usize; 4];
            place(&mut index, &kept, row);
            let elements: Vec<f32> = (0..extent(reduced))
                .map(|step| {
                    place(&mut index, reduced, step);
                    let [batch, channel, line, column] = index;
                    values[((batch * shape[1] + channel) * shape[2] + line) * shape[3] + column]
                })
                .collect();
            Tensor::from_slice(&elements)
                .unwrap()
                .sum()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0]
                .to_bits()
        })
        .collect()
}

#[test]
fn separated_axes_sum_each_row_with_the_bits_of_its_full_sum() {
    for shape in [[3usize, 5, 37, 41], [2, 1, 9, 600], [1, 3, 33, 1]] {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count)
            .map(|index| ((index * 7919 % 1013) as f32 - 506.0) / 97.0)
            .collect();
        let packed = Tensor::from_iter(values.iter().copied(), &shape).unwrap();
        // The same elements a constant step apart, and one element at every address.
        let stepped = packed.transpose(2, 3).unwrap().contiguous().unwrap();
        let stepped = stepped.transpose(2, 3).unwrap();
        let spread = Tensor::from_slice(&[0.3f32])
            .unwrap()
            .expand(&shape)
            .unwrap();

        let separated: [&[usize]; 4] = [&[0, 2, 3], &[0, 3], &[0, 2], &[1, 3]];
        for reduced in separated {
            let axes: Vec<isize> = reduced.iter().map(|&axis| axis as isize).collect();
            let options = ReduceOptions::new(axes, false);
            let bits = |tensor: &Tensor| {
                tensor
                    .sum_dims(&options)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            let expected = row_sums(&values, shape, reduced);
            assert_eq!(bits(&packed), expected, "packed {shape:?} {reduced:?}");
            assert_eq!(bits(&stepped), expected, "stepped {shape:?} {reduced:?}");
            assert_eq!(
                bits(&spread),
                row_sums(&vec![0.3; count], shape, reduced),
                "spread {shape:?} {reduced:?}"
            );
        }
    }
}
