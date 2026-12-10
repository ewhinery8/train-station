//! `all` and `any`: truthiness, empty identities, axes, rank zero, views and output dtypes.
use train_station::{Bf16, Bool, C64, C128, Element, ErrorKind, F16, Tensor};

use super::{INF, NAN, float_tensor, matrix, refusal, runtimes};

/// Each row with ATen's `all` then `any` result.
const TRUTH: [(&str, &[f32], bool, bool); 7] = [
    ("nan", &[NAN], true, true),
    ("negzero", &[-0.0], false, false),
    ("nan_zero", &[NAN, 0.0], false, true),
    ("inf", &[INF, 1.0], true, true),
    ("zeros", &[0.0, -0.0, 0.0], false, false),
    ("ones", &[1.0, 2.0, -3.0], true, true),
    ("mixed", &[1.0, 0.0], false, true),
];

fn truth(tensor: &Tensor) -> Vec<bool> {
    assert_eq!(tensor.dtype().name(), "bool");
    tensor
        .to_vec::<Bool>()
        .unwrap()
        .iter()
        .map(|value| value.0 == 1)
        .collect()
}

fn assert_truth<ElementType: Element>(output: Tensor, shape: &[usize], expected: &[bool]) {
    let dtype = if ElementType::descriptor().name() == "u8" {
        "u8"
    } else {
        "bool"
    };

    assert_eq!(output.dtype().name(), dtype);
    assert_eq!(output.shape(), shape);

    if dtype == "u8" {
        let expected: Vec<_> = expected.iter().copied().map(u8::from).collect();
        assert_eq!(output.to_vec::<u8>().unwrap(), expected);
    } else {
        assert_eq!(truth(&output), expected);
    }
}

fn check_truth_shapes<ElementType: Element>(samples: [ElementType; 4]) {
    // The first sample is zero; each other sample is independently nonzero.
    let input = Tensor::from_iter(
        [0, 0, 0, 1, 2, 3, 0, 0, 2, 0, 3, 1].map(|index| samples[index]),
        &[2, 3, 2],
    )
    .unwrap();
    let transposed = input.transpose(0, 1).unwrap();

    for every in [false, true] {
        let expected = if every {
            [false, false, true]
        } else {
            [false, true, true]
        };

        for keepdim in [false, true] {
            let output = if every {
                input.all_dims(&train_station::ReduceOptions::new([0, 1, 2], keepdim))
            } else {
                input.any_dims(&train_station::ReduceOptions::new([0, 1, 2], keepdim))
            }
            .unwrap();
            let shape = if keepdim { &[1, 1, 1][..] } else { &[][..] };
            assert_truth::<ElementType>(output, shape, &[!every]);

            for (source, dims, kept) in [
                (&input, [0, -1], [1, 3, 1]),
                (&transposed, [-1, 1], [3, 1, 1]),
            ] {
                let output = if every {
                    source.all_dims(&train_station::ReduceOptions::new(dims, keepdim))
                } else {
                    source.any_dims(&train_station::ReduceOptions::new(dims, keepdim))
                }
                .unwrap();
                let shape = if keepdim { &kept[..] } else { &[3][..] };
                assert_truth::<ElementType>(output, shape, &expected);
            }

            let output = if every {
                transposed.all_dim(-1, keepdim)
            } else {
                transposed.any_dim(-1, keepdim)
            }
            .unwrap();
            let expected = [false, false, !every, !every, true, true];
            let shape = if keepdim { &[3, 2, 1][..] } else { &[3, 2][..] };
            assert_truth::<ElementType>(output, shape, &expected);

            for shape in [&[0][..], &[2, 0, 3][..]] {
                let empty = Tensor::from_iter(std::iter::empty::<ElementType>(), shape).unwrap();
                let options = train_station::ReduceOptions::new(
                    (0..shape.len())
                        .map(|axis| axis as isize)
                        .collect::<Vec<_>>(),
                    keepdim,
                );
                let output = if every {
                    empty.all_dims(&options)
                } else {
                    empty.any_dims(&options)
                }
                .unwrap();
                let kept = vec![1; shape.len()];
                assert_truth::<ElementType>(output, if keepdim { &kept } else { &[] }, &[every]);

                for axis in 0..shape.len() {
                    let output = if every {
                        empty.all_dim(axis as isize, keepdim)
                    } else {
                        empty.any_dim(axis as isize, keepdim)
                    }
                    .unwrap();
                    let mut reduced = shape.to_vec();
                    if keepdim {
                        reduced[axis] = 1;
                    } else {
                        reduced.remove(axis);
                    }
                    let expected = vec![every; reduced.iter().product()];
                    assert_truth::<ElementType>(output, &reduced, &expected);
                }
            }

            for (index, sample) in samples.into_iter().enumerate() {
                let scalar = Tensor::from_iter([sample], &[]).unwrap();
                for dim in [None, Some(0), Some(-1)] {
                    let output = if every {
                        match dim {
                            Some(axis) => scalar.all_dim(axis, keepdim),
                            None => scalar.all(),
                        }
                    } else {
                        match dim {
                            Some(axis) => scalar.any_dim(axis, keepdim),
                            None => scalar.any(),
                        }
                    }
                    .unwrap();
                    assert_truth::<ElementType>(output, &[], &[index != 0]);
                }
            }
        }
    }
}

#[test]
fn truthiness_of_nan_infinity_and_signed_zero_equals_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values, all, any) in TRUTH {
                let input = float_tensor(values, &[values.len()]);
                for dim in [Some(0), None] {
                    assert_eq!(
                        truth(
                            &match dim {
                                Some(axis) => input.all_dim(axis, false),
                                None => input.all(),
                            }
                            .unwrap()
                        ),
                        [all],
                        "all {name}"
                    );
                    assert_eq!(
                        truth(
                            &match dim {
                                Some(axis) => input.any_dim(axis, false),
                                None => input.any(),
                            }
                            .unwrap()
                        ),
                        [any],
                        "any {name}"
                    );
                }
            }
        });
    }
}

#[test]
fn axes_keepdim_rank_zero_and_refusals_follow_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let rows = matrix().all_dim(1, false).unwrap();
            assert_eq!(rows.shape(), &[2]);
            assert_eq!(truth(&rows), [true, true]);
            assert_eq!(truth(&matrix().all().unwrap()), [true]);

            let kept = matrix().any_dim(0, true).unwrap();
            assert_eq!(kept.shape(), &[1, 3]);
            assert_eq!(truth(&kept), [true; 3]);

            let everything = matrix()
                .all_dims(&train_station::ReduceOptions::new([0, 1], true))
                .unwrap();
            assert_eq!(everything.shape(), &[1, 1]);

            // A column with a zero: only the lanes that hold one are false.
            let holes = float_tensor(&[1.0, 0.0, 3.0, 4.0, 5.0, 0.0], &[2, 3]);
            assert_eq!(
                truth(&holes.all_dim(0, false).unwrap()),
                [true, false, false]
            );
            assert_eq!(truth(&holes.any_dim(1, false).unwrap()), [true, true]);
            assert_eq!(truth(&holes.all_dim(-1, false).unwrap()), [false, false]);

            let scalar = Tensor::from_iter([3.5f32], &[]).unwrap();
            assert_eq!(truth(&scalar.all().unwrap()), [true]);
            assert_eq!(truth(&scalar.all_dim(0, false).unwrap()), [true]);
            assert_eq!(scalar.all_dim(-1, false).unwrap().shape(), &[] as &[usize]);
            assert_eq!(refusal(scalar.all_dim(1, false)), ErrorKind::Index);
            assert_eq!(refusal(matrix().all_dim(2, false)), ErrorKind::Index);
            assert_eq!(refusal(matrix().any_dim(-3, false)), ErrorKind::Index);
        });
    }
}

#[test]
fn empty_extents_give_the_identity_and_an_empty_output_publishes_nothing() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let none = Tensor::zeros(&[0]).unwrap();
            assert_eq!(truth(&none.all().unwrap()), [true]);
            assert_eq!(truth(&none.any().unwrap()), [false]);

            let rows = Tensor::zeros(&[2, 0]).unwrap();
            assert_eq!(truth(&rows.all_dim(1, false).unwrap()), [true, true]);
            assert_eq!(truth(&rows.any_dim(1, false).unwrap()), [false, false]);
            assert_eq!(rows.all_dim(0, false).unwrap().shape(), &[0]);

            let both = Tensor::zeros(&[0, 0]).unwrap();
            assert_eq!(both.all_dim(0, false).unwrap().shape(), &[0]);

            let columns = Tensor::zeros(&[0, 3]).unwrap();
            let kept = columns.any_dim(0, true).unwrap();
            assert_eq!(kept.shape(), &[1, 3]);
            assert_eq!(truth(&kept), [false; 3]);
        });
    }
}

#[test]
fn views_read_logical_lanes_and_the_output_is_detached() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let stored = float_tensor(&[1.0, 0.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
            let view = stored.transpose(0, 1).unwrap();

            // The view is [3, 2]: its lanes along dimension 1 are the stored rows.
            assert_eq!(truth(&view.all_dim(1, false).unwrap()), [true, false, true]);
            assert_eq!(truth(&view.all_dim(0, false).unwrap()), [false, true]);

            let expanded = float_tensor(&[0.0, 1.0], &[1, 2]).expand(&[3, 2]).unwrap();
            assert_eq!(truth(&expanded.any_dim(0, false).unwrap()), [false, true]);

            let tracked = float_tensor(&[1.0, 2.0], &[2]).requires_grad(true).unwrap();
            assert!(tracked.all().unwrap().retain_grad().is_err());
            assert!(tracked.any_dim(0, false).unwrap().retain_grad().is_err());
        });
    }
}

#[test]
fn integer_and_f64_inputs_produce_bool_truth_values() {
    for runtime in runtimes() {
        runtime.enter(|| {
            macro_rules! integers {
                ($($element:ty),* $(,)?) => {$(
                    check_truth_shapes::<$element>([0, 1, <$element>::MIN, <$element>::MAX]);
                )*};
            }

            integers!(i8, i16, i32, i64, i128);
            check_truth_shapes([0u8, 1, 1 << 7, u8::MAX]);
            check_truth_shapes([0u16, 1, 1 << 15, u16::MAX]);
            check_truth_shapes([0u32, 1, 1 << 31, u32::MAX]);
            check_truth_shapes([0u64, 1, 1 << 63, u64::MAX]);
            check_truth_shapes([0u128, 1, 1 << 127, u128::MAX]);
            check_truth_shapes([Bool(0), Bool(1), Bool(1), Bool(1)]);
            check_truth_shapes([-0.0f32, f32::from_bits(1), f32::NAN, f32::INFINITY]);
            check_truth_shapes([-0.0f64, f64::from_bits(1), f64::NAN, f64::INFINITY]);
            check_truth_shapes([
                F16::from_bits(0x8000),
                F16::from_bits(1),
                F16::from_bits(0x7e00),
                F16::from_bits(0x7c00),
            ]);
            check_truth_shapes([
                Bf16::from_bits(0x8000),
                Bf16::from_bits(1),
                Bf16::from_bits(0x7fc0),
                Bf16::from_bits(0x7f80),
            ]);
            check_truth_shapes([
                C64::new(-0.0, 0.0),
                C64::new(0.0, f32::from_bits(1)),
                C64::new(f32::NAN, 0.0),
                C64::new(0.0, f32::INFINITY),
            ]);
            check_truth_shapes([
                C128::new(-0.0, 0.0),
                C128::new(0.0, f64::from_bits(1)),
                C128::new(f64::NAN, 0.0),
                C128::new(0.0, f64::INFINITY),
            ]);
        });
    }
}

#[test]
fn mask_options_preserve_empty_axis_lists_and_refuse_dtype_requests() {
    let input = Tensor::from_slice(&[0u8, 2, 7, 0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    assert_eq!(input.all().unwrap().to_vec::<u8>().unwrap(), [0]);
    assert_eq!(input.any().unwrap().to_vec::<u8>().unwrap(), [1]);

    let options = train_station::ReduceOptions::new([], true);
    for output in [
        input.all_dims(&options).unwrap(),
        input.any_dims(&options).unwrap(),
    ] {
        assert_eq!(output.shape(), &[2, 2]);
        assert_eq!(output.to_vec::<u8>().unwrap(), [0, 1, 1, 0]);
    }

    let options =
        train_station::ReduceOptions::new([0], false).with_dtype(&train_station::BOOL_DTYPE);
    assert_eq!(refusal(input.all_dims(&options)), ErrorKind::Dtype);
    assert_eq!(refusal(input.any_dims(&options)), ErrorKind::Dtype);
}
