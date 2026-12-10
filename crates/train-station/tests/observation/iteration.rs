use std::cell::Cell;
use std::fmt::Debug;

use train_station::{BackwardOptions, TensorError, TensorIteratorExt};

use crate::common::*;
use crate::each_dtype;

/// Row-major values of `select(axis, index)` of a tensor with logical `shape`.
fn selected(values: &[f32], shape: &[usize], pick: (usize, usize)) -> Vec<f32> {
    let (axis, index) = pick;
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    (0..outer)
        .flat_map(|block| (0..inner).map(move |at| (block * shape[axis] + index) * inner + at))
        .map(|flat| values[flat])
        .collect()
}

fn check_dtype<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());
    let (matrix, matrix_values) = base(&[3, 4], dtype);
    let (row, row_values) = base(&[1, 4], dtype);

    let views = [
        (
            matrix.transpose(0, 1).unwrap(),
            vec![4, 3],
            permuted(&matrix_values, &[3, 4], &[1, 0]),
        ),
        (
            row.expand(&[3, 4]).unwrap(),
            vec![3, 4],
            (0..3).flat_map(|_| row_values.clone()).collect(),
        ),
        (matrix.clone(), vec![3, 4], matrix_values.clone()),
    ];

    for (view, shape, values) in views {
        let want = expected::<T>(&values, &shape, dtype);
        let items: Vec<Tensor> = view.iter().collect();
        assert_eq!(items.len(), want.len(), "{label}");
        assert_eq!(view.iter().len(), want.len(), "{label}");

        for (item, &value) in items.iter().zip(&want) {
            assert_eq!(item.shape(), [] as [usize; 0], "{label}");
            assert!(is(item.dtype(), dtype), "{label}");
            assert_eq!(item.to_vec::<T>().unwrap(), [value], "{label}");
        }

        let backwards: Vec<T> = view
            .iter()
            .rev()
            .map(|item| item.to_vec::<T>().unwrap()[0])
            .collect();
        let mut forwards = want.clone();
        forwards.reverse();
        assert_eq!(backwards, forwards, "{label}");

        for axis in [0isize, 1, -1, -2] {
            let wrapped = axis.rem_euclid(2) as usize;
            let items: Vec<Tensor> = view.iter_axis(axis).unwrap().collect();
            assert_eq!(items.len(), shape[wrapped], "{label}");

            for (index, item) in items.iter().enumerate() {
                let rest: Vec<usize> = (0..2)
                    .filter(|&dim| dim != wrapped)
                    .map(|dim| shape[dim])
                    .collect();
                assert_eq!(item.shape(), rest, "{label} axis {axis}");
                let part = selected(&values, &shape, (wrapped, index));
                assert_eq!(
                    item.to_vec::<T>().unwrap(),
                    expected::<T>(&part, &rest, dtype),
                    "{label} axis {axis} item {index}"
                );
            }
        }
    }
}

#[test]
fn items_of_every_dtype_follow_logical_order_over_strided_and_expanded_views() {
    each_dtype!(check_dtype);
}

fn check_degenerate<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());
    let (empty, _) = base(&[0, 3], dtype);
    assert_eq!(empty.iter().count(), 0, "{label}");
    assert_eq!(empty.iter_axis(0).unwrap().count(), 0, "{label}");
    assert_eq!(
        kind(empty.iter_axis(0).unwrap().collect_tensor(0)),
        ErrorKind::Shape,
        "{label}"
    );
    let columns: Vec<Tensor> = empty.iter_axis(1).unwrap().collect();
    assert_eq!(columns.len(), 3, "{label}");
    assert!(
        columns.iter().all(|column| column.shape() == [0]
            && column.numel() == 0
            && is(column.dtype(), dtype)),
        "{label}"
    );

    let (rows, _) = base(&[2, 0], dtype);
    assert_eq!(rows.iter_axis(0).unwrap().count(), 2, "{label}");
    assert_eq!(rows.iter_axis(1).unwrap().count(), 0, "{label}");

    let (scalar, values) = base(&[], dtype);
    let items: Vec<Tensor> = scalar.iter().collect();
    assert_eq!(items.len(), 1, "{label}");
    assert_eq!(
        items[0].to_vec::<T>().unwrap(),
        expected::<T>(&values, &[], dtype),
        "{label}"
    );
    assert_eq!(kind(scalar.iter_axis(0)), ErrorKind::Index, "{label}");
    assert_eq!(kind(scalar.iter_axis(-1)), ErrorKind::Index, "{label}");

    let (matrix, _) = base(&[2, 3], dtype);
    for axis in [2, -3, isize::MIN, isize::MAX] {
        assert_eq!(
            kind(matrix.iter_axis(axis)),
            ErrorKind::Index,
            "{label} {axis}"
        );
    }
}

#[test]
fn empty_rank_zero_and_bad_axes_behave_for_every_dtype() {
    each_dtype!(check_degenerate);
}

#[cfg(target_pointer_width = "64")]
fn check_empty_overflowing_slab<T: Element>(dtype: &Dtype) {
    let extent = 1usize << 32;
    let source = Tensor::from_iter(std::iter::empty::<T>(), &[extent, extent, 0]).unwrap();
    assert!(is(source.dtype(), dtype));
    assert_eq!(source.numel(), 0);

    for axis in [-1, 2] {
        let mut items = source.iter_axis(axis).unwrap();
        assert_eq!(items.len(), 0);
        assert_eq!(items.size_hint(), (0, Some(0)));
        let mut backwards = items.clone();
        assert!(backwards.next_back().is_none());
        assert!(backwards.next().is_none());
        assert!(backwards.next_back().is_none());
        assert!(items.next().is_none());
        assert!(items.next_back().is_none());
        assert!(items.nth(usize::MAX).is_none());
        assert!(items.nth_back(usize::MAX).is_none());
        assert!(items.next().is_none());
        assert!(items.next_back().is_none());
        assert_eq!(items.len(), 0);
        assert_eq!(items.size_hint(), (0, Some(0)));
        assert_eq!(items.clone().count(), 0);
        assert!(items.clone().last().is_none());
        assert_eq!(kind(items.collect_tensor(axis)), ErrorKind::Shape);
    }

    for axis in [3, -4, isize::MIN, isize::MAX] {
        assert_eq!(kind(source.iter_axis(axis)), ErrorKind::Index);
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn empty_axis_skips_hypothetical_overflowing_slab() {
    each_dtype!(check_empty_overflowing_slab);
}

#[test]
fn iterators_report_exact_sizes_and_items_alias_the_source_storage() {
    let (source, _) = base(&[3, 4], &F32_DTYPE);
    let mut items = source.iter();
    assert_eq!(items.size_hint(), (12, Some(12)));
    items.next();
    items.next_back();
    assert_eq!(items.len(), 10);
    let first = source.iter().next().unwrap();
    assert_eq!(address::<f32>(&first), address::<f32>(&source));
    let second_row = source.iter_axis(0).unwrap().nth(1).unwrap();
    assert_eq!(address::<f32>(&second_row), address::<f32>(&source) + 16);
}

#[test]
fn row_map_and_bulk_square_match_on_the_declared_domain() {
    for width in [1, 3, 5, 17, 33] {
        let values: Vec<f32> = (0..3 * width)
            .map(|index| (index % 13) as f32 - 6.25)
            .collect();
        let source = Tensor::from_iter(values, &[3, width]).unwrap();
        let views = [
            source.clone(),
            source.transpose(0, 1).unwrap(),
            source.reshape(&[3 * width]).unwrap(),
        ];

        for view in views {
            let input_values: Vec<f32> = view.logical_elements().unwrap().collect();
            assert_eq!(input_values, view.to_vec::<f32>().unwrap());

            if view.layout().is_contiguous() {
                assert_eq!(view.host_read::<f32>().unwrap().as_slice(), input_values);
            }

            let row_input = view.clone().requires_grad(true).unwrap();
            let bulk_input = view.requires_grad(true).unwrap();
            let rows = row_input
                .iter_axis(0)
                .unwrap()
                .map(|row| row.square())
                .collect_tensor(0)
                .unwrap();
            let whole = bulk_input.square().unwrap();
            let expected: Vec<u32> = input_values
                .iter()
                .map(|value| (value * value).to_bits())
                .collect();

            assert_eq!(rows.shape(), row_input.shape());
            assert_eq!(whole.shape(), rows.shape());
            assert_eq!(rows.dtype(), &F32_DTYPE);
            assert_eq!(whole.dtype(), rows.dtype());
            assert_eq!(rows.device(), row_input.device());
            assert_eq!(whole.device(), rows.device());

            for result in [&rows, &whole] {
                let actual: Vec<u32> = result
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(actual, expected);
            }

            let weights: Vec<f32> = (0..input_values.len())
                .map(|index| if index % 2 == 0 { 0.5 } else { -1.5 })
                .collect();
            let expected_gradient: Vec<u32> = input_values
                .iter()
                .zip(&weights)
                .map(|(value, weight)| (weight * (2.0 * value)).to_bits())
                .collect();
            let seed = Tensor::from_iter(weights, rows.shape()).unwrap();

            for (result, input) in [(&rows, &row_input), (&whole, &bulk_input)] {
                result
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(seed.clone())
                            .with_retain(false),
                    )
                    .unwrap();

                let actual: Vec<u32> = input
                    .grad()
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(actual, expected_gradient);
            }
        }
    }
}

#[test]
fn row_map_collect_stops_before_later_side_effects() {
    let input = Tensor::from_iter((0..9).map(|value| value as f32), &[3, 3]).unwrap();
    let calls = Cell::new(0);
    let result = input
        .iter_axis(0)
        .unwrap()
        .enumerate()
        .map(|(index, row)| {
            calls.set(calls.get() + 1);
            if index == 1 {
                Err(TensorError::new(ErrorKind::Execution, "second row refused"))
            } else {
                row.square()
            }
        })
        .collect_tensor(0);

    let error = result.err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(error.message(), "second row refused");
    assert_eq!(calls.get(), 2);
}
