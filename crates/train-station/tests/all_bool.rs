//! `all` on Bool input through the public API. The expectation is written here from the
//! definition (a lane is true when every stored byte in it is 1, an empty lane is true) with
//! row-major index arithmetic, not from the library's reduction plan.
use train_station::ops::All;
use train_station::{Bool, ErrorKind, ReduceOptions, SliceRange, Tensor, TensorError};

fn refusal(result: Result<Tensor, TensorError>) -> ErrorKind {
    match result {
        Err(error) => error.kind(),
        Ok(_) => panic!("the call must be refused"),
    }
}

/// A Bool tensor of `shape` whose element `index` is `pattern(index)`.
fn bools(shape: &[usize], pattern: impl Fn(usize) -> bool) -> Tensor {
    let count: usize = shape.iter().product();
    let values: Vec<Bool> = (0..count)
        .map(|index| Bool(u8::from(pattern(index))))
        .collect();
    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

fn logical(tensor: &Tensor) -> Vec<bool> {
    tensor
        .to_vec::<Bool>()
        .unwrap()
        .iter()
        .map(|value| value.0 == 1)
        .collect()
}

/// `all` over `axis` (or every axis) of a row-major `shape`, by the definition.
fn expected(values: &[bool], shape: &[usize], axis: Option<usize>) -> Vec<bool> {
    let Some(axis) = axis else {
        return vec![values.iter().all(|value| *value)];
    };

    let inner: usize = shape[axis + 1..].iter().product();
    let extent = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let mut out = Vec::new();
    for high in 0..outer {
        for low in 0..inner {
            out.push((0..extent).all(|step| values[(high * extent + step) * inner + low]));
        }
    }

    out
}

fn assert_bool_output(output: &Tensor, shape: &[usize], truth: &[bool]) {
    assert_eq!(output.dtype().name(), "bool");
    assert_eq!(output.shape(), shape);

    let bytes = output.to_vec::<Bool>().unwrap();
    assert!(
        bytes.iter().all(|value| value.0 <= 1),
        "stored bytes are 0 or 1"
    );
    assert_eq!(logical(output), truth);
}

#[test]
fn every_axis_keepdim_and_rank_matches_the_definition() {
    let cases: [(&[usize], usize); 4] =
        [(&[2, 3, 2, 2, 3], 2), (&[3, 4], 0), (&[3, 4], 1), (&[7], 0)];

    for (shape, axis) in cases {
        let input = bools(shape, |index| index % 11 != 3 && index % 29 != 4);
        let values = logical(&input);

        for keepdim in [false, true] {
            for signed in [axis as isize, axis as isize - shape.len() as isize] {
                let output = input.all_dim(signed, keepdim).unwrap();

                let mut out_shape: Vec<usize> = shape.to_vec();
                if keepdim {
                    out_shape[axis] = 1;
                } else {
                    out_shape.remove(axis);
                }

                assert_bool_output(&output, &out_shape, &expected(&values, shape, Some(axis)));
            }
        }

        for keepdim in [false, true] {
            let output = input
                .all_dims(&train_station::ReduceOptions::new(
                    (0..shape.len())
                        .map(|axis| axis as isize)
                        .collect::<Vec<_>>(),
                    keepdim,
                ))
                .unwrap();

            let out_shape = if keepdim {
                vec![1; shape.len()]
            } else {
                Vec::new()
            };

            assert_bool_output(&output, &out_shape, &expected(&values, shape, None));
        }
    }
}

#[test]
fn truth_values_of_all_true_all_false_and_one_false_lane() {
    for lanes in [1usize, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1000] {
        let rows = bools(&[3, lanes], |index| match index / lanes {
            0 => true,
            1 => index % lanes != lanes - 1,
            _ => false,
        });

        assert_bool_output(
            &rows.all_dim(1, false).unwrap(),
            &[3],
            &[true, false, false],
        );

        let first_false = bools(&[lanes], |index| index != 0);
        assert_bool_output(&first_false.all().unwrap(), &[], &[false]);
    }

    let ones = bools(&[100_003], |_| true);
    assert_bool_output(&ones.all().unwrap(), &[], &[true]);

    let last_false = bools(&[100_003], |index| index != 100_002);
    assert_bool_output(&last_false.all().unwrap(), &[], &[false]);
}

#[test]
fn rank_zero_empty_and_zero_output_shapes() {
    for value in [true, false] {
        let scalar = bools(&[], |_| value);
        for keepdim in [false, true] {
            assert_bool_output(&scalar.all_dim(0, keepdim).unwrap(), &[], &[value]);
        }
    }

    let rows = bools(&[0, 3], |_| false);
    assert_bool_output(&rows.all_dim(0, false).unwrap(), &[3], &[true; 3]);
    assert_bool_output(&rows.all_dim(0, true).unwrap(), &[1, 3], &[true; 3]);
    assert_bool_output(&rows.all().unwrap(), &[], &[true]);
    assert_bool_output(&rows.all_dim(1, false).unwrap(), &[0], &[]);

    let columns = bools(&[2, 0], |_| false);
    assert_bool_output(&columns.all_dim(0, false).unwrap(), &[0], &[]);
    assert_bool_output(&columns.all_dim(1, false).unwrap(), &[2], &[true; 2]);

    let nothing = bools(&[0], |_| false);
    assert_bool_output(&nothing.all().unwrap(), &[], &[true]);
}

#[test]
fn offset_transposed_and_expanded_views_read_their_logical_elements() {
    let base = bools(&[3, 16], |index| index % 16 != 0 && index != 33);
    let columns = base.slice(1, SliceRange::new(1, 9)).unwrap();
    let values = logical(&columns);
    assert_eq!(values.len(), 24);

    assert_bool_output(
        &columns.all_dim(1, false).unwrap(),
        &[3],
        &expected(&values, &[3, 8], Some(1)),
    );
    assert_bool_output(
        &columns.all_dim(0, false).unwrap(),
        &[8],
        &expected(&values, &[3, 8], Some(0)),
    );

    let grid = bools(&[3, 5], |index| index != 7);
    let transposed = grid.transpose(0, 1).unwrap();
    let values = logical(&transposed);

    for axis in [0usize, 1] {
        let output = transposed.all_dim(axis as isize, false).unwrap();
        let shape = [5, 3];
        let mut out_shape = shape.to_vec();
        out_shape.remove(axis);
        assert_bool_output(&output, &out_shape, &expected(&values, &shape, Some(axis)));
    }

    let row = bools(&[1, 4], |index| index != 2);
    let expanded = row.expand(&[3, 4]).unwrap();
    assert_bool_output(&expanded.all_dim(1, false).unwrap(), &[3], &[false; 3]);
    assert_bool_output(
        &expanded.all_dim(0, false).unwrap(),
        &[4],
        &[true, true, false, true],
    );
}

#[test]
fn the_input_bytes_are_unchanged_and_axes_outside_the_rank_are_refused() {
    let input = bools(&[2, 3], |index| index != 4);
    let before = input.to_vec::<Bool>().unwrap();

    for axis in [2isize, -3, 7] {
        assert_eq!(
            refusal(input.all_dim(axis, false)),
            ErrorKind::Index,
            "axis {axis}"
        );
    }

    let multiple = input
        .apply(All::new(ReduceOptions::new([0isize, 1], false)))
        .unwrap();
    assert_bool_output(&multiple, &[], &[false]);

    assert_eq!(input.to_vec::<Bool>().unwrap(), before);
}

#[test]
fn the_output_is_detached_even_for_a_tracked_float_input() {
    let flags = bools(&[4], |index| index % 2 == 0);
    let reduced = flags.all_dim(0, false).unwrap();
    assert!(reduced.retain_grad().is_err());
    assert_eq!(logical(&reduced), [false]);

    let tracked = Tensor::from_slice(&[1.0f32, 2.0, 0.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let from_float = tracked.all_dim(0, false).unwrap();
    assert!(from_float.retain_grad().is_err());
    assert_bool_output(&from_float, &[], &[false]);
}
