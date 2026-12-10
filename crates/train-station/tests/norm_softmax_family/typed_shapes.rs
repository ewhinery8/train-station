use train_station::{
    BackwardOptions, C128, F32_DTYPE, F64_DTYPE, NormOptions, ReduceOptions, Tensor,
};

use super::shape_classes::{
    assert_values, axes, differentiable, dtypes, groups, read, seed, shape_classes,
};

fn exponential(value: C128) -> C128 {
    C128::new(
        value.re.exp() * value.im.cos(),
        value.re.exp() * value.im.sin(),
    )
}

#[test]
fn typed_logsumexp_covers_shape_classes_and_nonuniform_seeds() {
    for dtype in dtypes() {
        for class in shape_classes(dtype) {
            for dims in axes(class.input.shape()) {
                let (slots, count, _) = groups(class.input.shape(), &dims);
                let mut sums = vec![C128::new(0.0, 0.0); count];
                for (&slot, &source) in slots.iter().zip(&class.source) {
                    sums[slot] += exponential(class.values[source]);
                }

                let expected: Vec<C128> = sums
                    .iter()
                    .map(|value| C128::new(value.re.hypot(value.im).ln(), value.im.atan2(value.re)))
                    .collect();

                for keepdim in [false, true] {
                    let output = class
                        .input
                        .logsumexp_dims(&ReduceOptions::new(dims.clone(), keepdim))
                        .unwrap();

                    let expected_shape: Vec<usize> = class
                        .input
                        .shape()
                        .iter()
                        .enumerate()
                        .filter_map(|(axis, &extent)| {
                            let reduced = dims.is_empty()
                                || dims.iter().any(|&dim| {
                                    dim.rem_euclid(class.input.shape().len() as isize) as usize
                                        == axis
                                });
                            if reduced {
                                keepdim.then_some(1)
                            } else {
                                Some(extent)
                            }
                        })
                        .collect();

                    assert_eq!(output.shape(), expected_shape);
                    assert_eq!(
                        output.dtype(),
                        if differentiable(dtype) {
                            dtype
                        } else {
                            &F32_DTYPE
                        }
                    );
                    assert_values(&output, &expected);

                    if differentiable(dtype) {
                        let (cotangent, seeds) = seed(&output);
                        let published = read(&output);
                        let mut gradient = vec![C128::new(0.0, 0.0); class.values.len()];

                        for (&slot, &source) in slots.iter().zip(&class.source) {
                            gradient[source] += seeds[slot]
                                * exponential(class.values[source] - published[slot]).conj();
                        }

                        output
                            .backward_with(
                                BackwardOptions::new()
                                    .with_seed(cotangent)
                                    .with_retain(true),
                            )
                            .unwrap();

                        let actual = class.leaf.grad().unwrap();
                        assert_eq!(actual.shape(), class.leaf.shape());
                        assert_eq!(actual.dtype(), dtype);
                        assert_values(&actual, &gradient);
                        class.leaf.zero_grad().unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn typed_norm_covers_heap_rank_views_orders_and_nonuniform_seeds() {
    for dtype in dtypes().into_iter().filter(|dtype| differentiable(dtype)) {
        for class in shape_classes(dtype) {
            for dims in axes(class.input.shape()) {
                let (slots, count, extent) = groups(class.input.shape(), &dims);
                for order in [
                    0.0f32,
                    1.0,
                    2.0,
                    3.0,
                    -1.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ] {
                    for keepdim in [false, true] {
                        let options = NormOptions::new(order, Some(dims.clone().into()), keepdim);

                        if extent == 0 && (order < 0.0 || order.is_infinite()) {
                            assert!(class.input.norm_dims(&options).is_err());
                            continue;
                        }

                        // Every nonempty floating fixture consists of unit-modulus numbers.
                        let norm = if order == 0.0 {
                            extent as f64
                        } else if extent == 0 {
                            0.0
                        } else if order.is_infinite() {
                            1.0
                        } else {
                            (extent as f64).powf(1.0 / f64::from(order))
                        };

                        let output = class.input.norm_dims(&options).unwrap();
                        assert_eq!(output.numel(), count);

                        let real_dtype = match dtype.identity().name {
                            "c64" => &F32_DTYPE,
                            "c128" => &F64_DTYPE,
                            _ => dtype,
                        };
                        assert_eq!(output.dtype(), real_dtype);
                        assert_values(&output, &vec![C128::new(norm, 0.0); count]);

                        let (cotangent, seeds) = seed(&output);
                        let mut gradient = vec![C128::new(0.0, 0.0); class.values.len()];

                        for (&slot, &source) in slots.iter().zip(&class.source) {
                            let scale = if order == 0.0 {
                                0.0
                            } else if order.is_infinite() {
                                seeds[slot].re / extent as f64
                            } else {
                                seeds[slot].re / norm.powf(f64::from(order) - 1.0)
                            };
                            gradient[source] += class.values[source] * C128::new(scale, 0.0);
                        }

                        output
                            .backward_with(
                                BackwardOptions::new()
                                    .with_seed(cotangent)
                                    .with_retain(true),
                            )
                            .unwrap();

                        let actual = class.leaf.grad().unwrap();
                        assert_eq!(actual.shape(), class.leaf.shape());
                        assert_eq!(actual.dtype(), dtype);
                        assert_values(&actual, &gradient);
                        class.leaf.zero_grad().unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn typed_softmax_covers_shape_classes_and_nonuniform_seeds() {
    for dtype in dtypes().into_iter().filter(|dtype| dtype.caps().real_float) {
        for class in shape_classes(dtype) {
            for dim in [0, -1] {
                let (slots, count, _) = groups(class.input.shape(), &[dim]);

                let mut sums = vec![0.0; count];
                for (&slot, &source) in slots.iter().zip(&class.source) {
                    sums[slot] += class.values[source].re.exp();
                }

                for logarithmic in [false, true] {
                    let expected: Vec<C128> = slots
                        .iter()
                        .zip(&class.source)
                        .map(|(&slot, &source)| {
                            let value = class.values[source].re;
                            C128::new(
                                if logarithmic {
                                    value - sums[slot].ln()
                                } else {
                                    value.exp() / sums[slot]
                                },
                                0.0,
                            )
                        })
                        .collect();

                    let output = if logarithmic {
                        class.input.log_softmax(dim)
                    } else {
                        class.input.softmax(dim)
                    }
                    .unwrap();

                    assert_eq!(output.shape(), class.input.shape());
                    assert_eq!(output.dtype(), dtype);
                    assert_values(&output, &expected);

                    let (cotangent, seeds) = seed(&output);
                    let published = read(&output);
                    let mut totals = vec![0.0; count];

                    for (index, &slot) in slots.iter().enumerate() {
                        totals[slot] += if logarithmic {
                            seeds[index].re
                        } else {
                            seeds[index].re * published[index].re
                        };
                    }

                    let mut gradient = vec![C128::new(0.0, 0.0); class.values.len()];
                    for (index, (&slot, &source)) in slots.iter().zip(&class.source).enumerate() {
                        let value = if logarithmic {
                            seeds[index].re - published[index].re.exp() * totals[slot]
                        } else {
                            published[index].re * (seeds[index].re - totals[slot])
                        };
                        gradient[source] += C128::new(value, 0.0);
                    }

                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(cotangent)
                                .with_retain(true),
                        )
                        .unwrap();

                    let actual = class.leaf.grad().unwrap();
                    assert_eq!(actual.shape(), class.leaf.shape());
                    assert_eq!(actual.dtype(), dtype);
                    assert_values(&actual, &gradient);
                    class.leaf.zero_grad().unwrap();
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_normalization_family_never_visits_overflowing_rows() {
    let shape = [1usize << 32, 1usize << 32, 0];

    for dtype in dtypes() {
        let operations = if dtype.caps().real_float {
            5
        } else if dtype.caps().complex {
            3
        } else {
            1
        };
        for operation in 0..operations {
            let input = Tensor::zeros(&shape)
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(differentiable(dtype))
                .unwrap();

            let output = match operation {
                0 => input.logsumexp_dims(&ReduceOptions::new([0, 1], false)),
                1 => input.norm_dims(&NormOptions::new(2.0, None, false)),
                2 => input.norm_dims(&NormOptions::new(2.0, Some(vec![0, 1].into()), false)),
                3 => input.softmax(-1),
                _ => input.log_softmax(-1),
            }
            .unwrap();

            let expected_shape: &[usize] = match operation {
                0 | 2 => &[0],
                1 => &[],
                _ => &shape,
            };

            assert_eq!(output.shape(), expected_shape);
            if operation == 1 {
                assert_values(&output, &[C128::new(0.0, 0.0)]);
            } else {
                assert_eq!(output.numel(), 0);
                assert!(read(&output).is_empty());
            }

            if differentiable(dtype) {
                let (cotangent, _) = seed(&output);
                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(cotangent)
                            .with_retain(false),
                    )
                    .unwrap();
                let gradient = input.grad().unwrap();
                assert_eq!(gradient.shape(), shape);
                assert_eq!(gradient.numel(), 0);
            }
        }
    }
}

#[test]
fn every_normalization_dtype_checks_axes_before_running() {
    for dtype in dtypes() {
        super::shape_classes::assert_axis_errors(dtype, |input, dims| {
            input.logsumexp_dims(&ReduceOptions::new(dims.to_vec(), false))
        });

        if differentiable(dtype) {
            super::shape_classes::assert_axis_errors(dtype, |input, dims| {
                input.norm_dims(&NormOptions::new(2.0, Some(dims.to_vec().into()), false))
            });
        }

        if dtype.caps().real_float {
            let input = Tensor::zeros(&[1; 9]).unwrap().cast(dtype).unwrap();

            for dim in [-10, 9] {
                for output in [input.softmax(dim), input.log_softmax(dim)] {
                    assert_eq!(
                        output.map(|_| ()).unwrap_err().kind(),
                        train_station::ErrorKind::Index
                    );
                }
            }
        }
    }
}
