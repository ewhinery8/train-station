//! Typed unbatched and heap-rank losses, including all differentiable probability operands.
use train_station::{
    BF16_DTYPE, BackwardOptions, CrossEntropyOptions, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I64_DTYPE, LossReduction, Tensor, TensorOptions, U8_DTYPE,
};

fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn numbers(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

fn compare(actual: &Tensor, expected: &[f64]) {
    let tolerance = match actual.dtype().name() {
        "f64" => 2e-12,
        "f16" => 0.003,
        "bf16" => 0.025,
        _ => 2e-6,
    };

    let actual = numbers(actual);
    assert_eq!(actual.len(), expected.len());

    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{actual} != {expected}"
        );
    }
}

fn definition(shape: &[usize], probabilities: bool, options: CrossEntropyOptions) -> [Vec<f64>; 4] {
    let spatial = shape.get(2..).unwrap_or(&[]).iter().product::<usize>();
    let rows = if shape.len() == 1 {
        1
    } else {
        shape[0] * spatial
    };
    let count: usize = shape.iter().product();
    let logits: Vec<f64> = (0..count)
        .map(|index| (index % 7) as f64 * 0.25 - 0.75)
        .collect();
    let mut losses = vec![0.0; rows];
    let mut logits_gradient = vec![0.0; count];
    let mut target_gradient = vec![0.0; count];
    let mut weight_gradient = vec![0.0; 4];
    let smoothing = options.label_smoothing();

    for (row, loss) in losses.iter_mut().enumerate() {
        let index = |class| {
            if shape.len() == 1 {
                class
            } else {
                (row / spatial * 4 + class) * spatial + row % spatial
            }
        };

        let maximum = (0..4)
            .map(|class| logits[index(class)])
            .fold(f64::NEG_INFINITY, f64::max);
        let denominator = (0..4)
            .map(|class| (logits[index(class)] - maximum).exp())
            .sum::<f64>();

        let weighted_target = |class| {
            let target = if probabilities {
                [0.125, 0.25, 0.5, 0.125][class]
            } else {
                if class == row % 4 { 1.0 } else { 0.0 }
            };
            let smoothed = (1.0 - smoothing) * target + smoothing / 4.0;
            smoothed
                * if probabilities {
                    0.5 + class as f64 * 0.5
                } else {
                    1.0
                }
        };

        let total = (0..4).map(weighted_target).sum::<f64>();
        let seed = if options.reduction() == LossReduction::None {
            (row % 5) as f64 * 0.25 - 0.5
        } else {
            -0.75
        };
        let scale = seed
            / if options.reduction() == LossReduction::Mean {
                rows as f64
            } else {
                1.0
            };

        for class in 0..4 {
            let log_probability = logits[index(class)] - maximum - denominator.ln();
            *loss -= weighted_target(class) * log_probability;
            logits_gradient[index(class)] =
                (log_probability.exp() * total - weighted_target(class)) * scale;
            target_gradient[index(class)] =
                -(1.0 - smoothing) * (0.5 + class as f64 * 0.5) * log_probability * scale;
            let target = (1.0 - smoothing) * [0.125, 0.25, 0.5, 0.125][class] + smoothing / 4.0;
            weight_gradient[class] -= target * log_probability * scale;
        }
    }

    if options.reduction() != LossReduction::None {
        losses = vec![
            losses.iter().sum::<f64>()
                / if options.reduction() == LossReduction::Mean {
                    rows as f64
                } else {
                    1.0
                },
        ];
    }

    [losses, logits_gradient, target_gradient, weight_gradient]
}

fn check(shape: &[usize], dtype: &Dtype, target_dtype: &Dtype) {
    let count = shape.iter().product::<usize>();
    let class_axis = usize::from(shape.len() > 1);
    let target_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &size)| (axis != class_axis).then_some(size))
        .collect();
    let rows = target_shape.iter().product::<usize>();
    let spatial = shape.get(2..).unwrap_or(&[]).iter().product::<usize>();
    let probabilities = dtype == target_dtype;

    for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
        for smoothing in [0.0, 0.25] {
            let options = CrossEntropyOptions::new()
                .with_reduction(reduction)
                .with_label_smoothing(smoothing);

            let logits = tensor(
                &(0..count)
                    .map(|index| (index % 7) as f64 * 0.25 - 0.75)
                    .collect::<Vec<_>>(),
                shape,
                dtype,
            )
            .requires_grad(true)
            .unwrap();

            let target = if probabilities {
                tensor(
                    &(0..count)
                        .map(|index| [0.125, 0.25, 0.5, 0.125][(index / spatial) % 4])
                        .collect::<Vec<_>>(),
                    shape,
                    dtype,
                )
                .requires_grad(true)
                .unwrap()
            } else {
                Tensor::from_iter((0..rows).map(|row| (row % 4) as i64), &target_shape)
                    .unwrap()
                    .cast(target_dtype)
                    .unwrap()
            };

            let weight = tensor(&[0.5, 1.0, 1.5, 2.0], &[4], dtype)
                .requires_grad(probabilities)
                .unwrap();

            let output = if probabilities {
                if reduction == LossReduction::Mean && smoothing == 0.0 {
                    logits.cross_entropy_weighted(&target, &weight)
                } else {
                    logits.cross_entropy_weighted_with(&target, &weight, options)
                }
            } else {
                logits.cross_entropy_with(&target, options)
            }
            .unwrap();

            let expected = definition(shape, probabilities, options);
            let output_shape = if reduction == LossReduction::None {
                target_shape.as_slice()
            } else {
                &[]
            };

            assert_eq!(output.shape(), output_shape);
            assert_eq!(output.dtype(), dtype);
            compare(&output, &expected[0]);

            let seed = if reduction == LossReduction::None {
                (0..rows)
                    .map(|row| (row % 5) as f64 * 0.25 - 0.5)
                    .collect::<Vec<_>>()
            } else {
                vec![-0.75]
            };

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(tensor(&seed, output_shape, dtype))
                        .with_retain(false),
                )
                .unwrap();

            let gradient = logits.grad().unwrap();
            assert_eq!(gradient.shape(), shape);
            assert_eq!(gradient.dtype(), dtype);
            compare(&gradient, &expected[1]);

            if probabilities {
                compare(&target.grad().unwrap(), &expected[2]);
                compare(&weight.grad().unwrap(), &expected[3]);
            }
        }
    }
}

#[test]
fn typed_unbatched_spatial_and_heap_rank_index_and_probability_targets_have_seeded_vjps() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for shape in [&[4][..], &[2, 4, 2, 1, 2], &[2, 4, 1, 1, 1, 1, 1, 2, 2]] {
            for target_dtype in [&I64_DTYPE, &U8_DTYPE, dtype] {
                check(shape, dtype, target_dtype);
            }
        }
    }
}

#[test]
fn huge_empty_logits_do_not_overflow_the_loss_row_count_or_its_seeded_vjp() {
    if usize::BITS < 64 {
        return;
    }

    let huge = usize::try_from(1u64 << 32).unwrap();
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for shape in [&[huge, huge, 0][..], &[0, 4, huge, huge]] {
            let logits = Tensor::zeros_with(shape, TensorOptions::new(dtype))
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let target_shape = [&shape[..1], &shape[2..]].concat();

            for probabilities in [false, true] {
                let target = Tensor::zeros_with(
                    if probabilities { shape } else { &target_shape },
                    TensorOptions::new(if probabilities { dtype } else { &I64_DTYPE }),
                )
                .unwrap();

                let output = logits
                    .cross_entropy_with(
                        &target,
                        CrossEntropyOptions::new().with_reduction(LossReduction::None),
                    )
                    .unwrap();

                assert_eq!(output.shape(), target_shape);
                assert!(numbers(&output).is_empty());

                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(
                                Tensor::zeros_with(output.shape(), TensorOptions::new(dtype))
                                    .unwrap(),
                            )
                            .with_retain(false),
                    )
                    .unwrap();

                let gradient = logits.grad().unwrap();
                assert_eq!(gradient.shape(), shape);
                assert!(numbers(&gradient).is_empty());

                logits.zero_grad().unwrap();
            }
        }
    }
}

#[test]
fn an_empty_class_axis_with_unrepresentable_loss_rows_is_a_shape_error() {
    if usize::BITS < 64 {
        return;
    }

    let huge = usize::try_from(1u64 << 32).unwrap();
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let logits = Tensor::zeros_with(&[huge, 0, huge], TensorOptions::new(dtype)).unwrap();

        for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
            let result = logits.cross_entropy_with(
                &logits,
                CrossEntropyOptions::new().with_reduction(reduction),
            );

            assert_eq!(result.map(|_| ()).unwrap_err().kind(), ErrorKind::Shape);
        }
    }
}
