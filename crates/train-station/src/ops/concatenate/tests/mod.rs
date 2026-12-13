//! Concatenate: ragged and empty inputs, offset views with padding gradients and inputs past 4096.

pub(super) mod dtype;

use super::*;
use crate::dtype::Bool;

#[test]
fn ragged_concatenate_errors_and_empty_axis_adds() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let ragged = Tensor::from_iter([1.0f32, 2.0, 3.0], &[3]).unwrap();
    assert!(matches!(
        Tensor::concatenate(&[&left, &ragged], 0),
        Err(error) if error.kind() == ErrorKind::Shape
    ));
    assert!(matches!(
        Tensor::concatenate(&[], 0),
        Err(error) if error.kind() == ErrorKind::Shape
    ));

    let empty = Tensor::zeros(&[0]).unwrap();
    let ones = Tensor::from_slice(&[7.0f32]).unwrap();
    let joined = Tensor::concatenate(&[&empty, &ones], 0).unwrap();
    assert_eq!(joined.shape(), &[1]);
    assert_eq!(joined.to_vec::<f32>().unwrap(), [7.0]);

    let wide = Tensor::from_iter([1.0f32, 2.0], &[1, 2]).unwrap();
    let narrow = Tensor::zeros(&[1, 0]).unwrap();
    let mismatched = Tensor::zeros(&[2, 0]).unwrap();
    assert!(matches!(
        Tensor::concatenate(&[&wide, &mismatched], 1),
        Err(error) if error.kind() == ErrorKind::Shape
    ));
    let added = Tensor::concatenate(&[&wide, &narrow], 1).unwrap();
    assert_eq!(added.shape(), &[1, 2]);

    let row = Tensor::zeros(&[0]).unwrap();
    let matrix = Tensor::zeros(&[1, 0]).unwrap();
    assert!(matches!(
        Tensor::concatenate(&[&row, &matrix], 0),
        Err(error) if error.kind() == ErrorKind::Shape
    ));
}

#[test]
fn offset_inputs_copy_the_view_and_padding_keeps_source_gradients() {
    let base = Tensor::from_slice(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();
    let view = base.slice(0, crate::layout::SliceRange::new(1, 3)).unwrap();
    let tail = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let joined = Tensor::concatenate(&[&view, &tail], 0).unwrap();
    assert_eq!(joined.to_vec::<f32>().unwrap(), [20.0, 30.0, 1.0, 2.0]);

    let source = Tensor::from_slice(&[1.0f32, 2.0, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let pad = Tensor::zeros(&[1]).unwrap();
    let padded = Tensor::concatenate(&[&pad, &source, &pad], 0).unwrap();
    let windows = padded
        .unfold(crate::Unfold {
            dim: 0,
            size: 3,
            step: 1,
        })
        .unwrap();
    let pooled = windows
        .mean_dims(&crate::ReduceOptions::new([-1isize], false))
        .unwrap()
        .sum()
        .unwrap();

    pooled.backward().unwrap();

    let third = (1.0f64 / 3.0) as f32;
    let grad = source.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(grad, [third + third, third + third + third, third + third]);

    let flags = Tensor::from_bool_slice(&[true, false]).unwrap();
    let more = Tensor::from_bool_slice(&[true]).unwrap();
    let bits = Tensor::concatenate(&[&flags, &more], 0).unwrap();
    assert_eq!(bits.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0), Bool(1)]);

    let left = Tensor::from_slice(&[1i64, 2]).unwrap();
    let right = Tensor::from_slice(&[3i64]).unwrap();
    assert_eq!(
        Tensor::concatenate(&[&left, &right], 0)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, 2, 3]
    );
}

#[test]
fn concatenate_records_every_input_past_4096() {
    for count in [4095usize, 4096, 4097] {
        let empty = Tensor::zeros(&[0]).unwrap();
        let refs: Vec<&Tensor> = (0..count).map(|_| &empty).collect();
        assert_eq!(Tensor::concatenate(&refs, 0).unwrap().shape(), &[0]);

        let inputs: Vec<Tensor> = (0..count)
            .map(|_| {
                Tensor::from_slice(&[1.0f32])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap()
            })
            .collect();
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let joined = Tensor::concatenate(&refs, 0).unwrap();
        assert_eq!(joined.shape(), &[count]);
        joined.sum().unwrap().backward().unwrap();
        assert!(
            inputs
                .iter()
                .all(|input| { input.grad().unwrap().to_vec::<f32>().unwrap() == [1.0] })
        );
    }

    let repeated = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let refs: Vec<&Tensor> = (0..4097).map(|_| &repeated).collect();

    Tensor::concatenate(&refs, 0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(repeated.grad().unwrap().to_vec::<f32>().unwrap(), [4097.0]);
}
