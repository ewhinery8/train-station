//! Independent class-index loss/VJP, masking classes and legacy result contracts.

use super::{CrossEntropy, CrossEntropyOptions, LossReduction};
use crate::{BackwardOptions, ErrorKind, Tensor};

fn oracle(values: &[f32], targets: &[i64], smoothing: f64) -> (Vec<f64>, Vec<f64>) {
    let mut losses = vec![0.0; 4];
    let mut gradients = vec![0.0; 12];

    for row in 0..4 {
        if targets[row] == -100 {
            continue;
        }
        let index = |class| (row / 2 * 3 + class) * 2 + row % 2;
        let logits: Vec<_> = (0..3)
            .map(|class| f64::from(values[index(class)]))
            .collect();
        let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denominator: f64 = logits.iter().map(|value| (value - maximum).exp()).sum();

        for class in 0..3 {
            let target = if class == targets[row] as usize {
                1.0 - smoothing
            } else {
                0.0
            } + smoothing / 3.0;
            losses[row] -= target * (logits[class] - maximum - denominator.ln());
            gradients[index(class)] = (logits[class] - maximum).exp() / denominator - target;
        }
    }

    (losses, gradients)
}

#[test]
fn spatial_class_projection_smoothing_and_signed_seeded_vjp_match_independent_oracle() {
    let values = [
        1.0f32, -2.0, 0.5, 3.0, -0.5, 2.0, 4.0, 1.0, -3.0, 2.0, 0.0, -1.0,
    ];
    let targets = [0i64, 2, -100, 1];
    for smoothing in [0.0, 0.2, 1.0] {
        let (losses, gradients) = oracle(&values, &targets, smoothing);
        for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
            let input = Tensor::from_slice(&values)
                .unwrap()
                .reshape(&[2, 3, 2])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let target = Tensor::from_slice(&targets)
                .unwrap()
                .reshape(&[2, 2])
                .unwrap();
            let options = CrossEntropyOptions::new()
                .with_reduction(reduction)
                .with_label_smoothing(smoothing);

            let output = input.cross_entropy_with(&target, options).unwrap();
            let expected = match reduction {
                LossReduction::None => losses.clone(),
                LossReduction::Sum => vec![losses.iter().sum()],
                LossReduction::Mean => vec![losses.iter().sum::<f64>() / 3.0],
            };

            for (actual, truth) in output.to_vec::<f32>().unwrap().into_iter().zip(expected) {
                assert!(
                    (f64::from(actual) - truth).abs()
                        <= 8.0 * f64::from(f32::EPSILON) * truth.abs().max(1.0)
                );
            }

            let row_seeds = [0.5f32, -0.75, 1.25, -0.125];
            let seed = if reduction == LossReduction::None {
                Tensor::from_slice(&row_seeds)
                    .unwrap()
                    .reshape(&[2, 2])
                    .unwrap()
            } else {
                Tensor::scalar(-0.75f32).unwrap()
            };

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: true,
                })
                .unwrap();

            let actual = input.grad().unwrap().to_vec::<f32>().unwrap();
            for (index, (&actual, &unseeded)) in actual.iter().zip(&gradients).enumerate() {
                let row = index / 6 * 2 + index % 2;
                let scale = if reduction == LossReduction::None {
                    f64::from(row_seeds[row])
                } else if reduction == LossReduction::Mean {
                    -0.25
                } else {
                    -0.75
                };
                let truth = unseeded * scale;
                assert!(
                    (f64::from(actual) - truth).abs()
                        <= 8.0 * f64::from(f32::EPSILON) * truth.abs().max(1.0)
                );
            }

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                actual.iter().map(|value| value * 2.0).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn ignored_nonfinite_classes_and_seed_exceptions_follow_logsoftmax_vjp() {
    for smoothing in [0.0, 0.2, 1.0] {
        for values in [
            [0.0f32, 1.0, 2.0],
            [f32::NEG_INFINITY, 0.0, 1.0],
            [f32::INFINITY, 0.0, 1.0],
            [f32::NEG_INFINITY; 3],
            [f32::NAN, 0.0, 1.0],
        ] {
            for seed in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0] {
                let input = Tensor::from_slice(&values)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let target = Tensor::scalar(-100i64).unwrap();

                let output = input
                    .cross_entropy_with(
                        &target,
                        CrossEntropyOptions::new().with_label_smoothing(smoothing),
                    )
                    .unwrap();
                assert!(output.to_vec::<f32>().unwrap()[0].is_nan());

                output
                    .backward_with(BackwardOptions {
                        seed: Some(Tensor::scalar(seed).unwrap()),
                        retain: false,
                    })
                    .unwrap();

                let gradient = input.grad().unwrap().to_vec::<f32>().unwrap();
                if values[0].is_finite()
                    || (values[0] == f32::NEG_INFINITY && values[1].is_finite())
                {
                    assert_eq!(
                        gradient
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        [0; 3]
                    );
                } else {
                    assert!(gradient.iter().all(|value| value.is_nan()));
                }
            }
        }

        for seed in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0] {
            let input = Tensor::from_slice(&[-1e4f32, 0.0])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = input
                .cross_entropy_with(
                    &Tensor::scalar(0i64).unwrap(),
                    CrossEntropyOptions::new().with_label_smoothing(smoothing),
                )
                .unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::scalar(seed).unwrap()),
                    retain: false,
                })
                .unwrap();

            let gradient = input.grad().unwrap().to_vec::<f32>().unwrap();

            if seed.is_nan() || (smoothing > 0.0 && seed.is_infinite()) {
                assert!(gradient.iter().all(|value| value.is_nan()));
            } else if seed.is_infinite() {
                assert!(gradient[0].is_nan());
                assert_eq!(gradient[1], seed);
            } else {
                assert_eq!(gradient[0].to_bits(), (-seed).to_bits());
                assert_eq!(gradient[1].to_bits(), 0);
            }
        }
    }
}

#[test]
fn invalid_targets_empty_batches_and_unsmoothed_native_branches_are_preserved() {
    let input = Tensor::zeros(&[2, 3]).unwrap();
    let invalid = Tensor::from_slice(&[3i64, -1]).unwrap();

    for smoothing in [0.0, 1.0] {
        let output = input
            .cross_entropy_with(
                &invalid,
                CrossEntropyOptions::new().with_label_smoothing(smoothing),
            )
            .unwrap();
        let error = output.to_vec::<f32>().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Index);
        assert!(error.to_string().contains("index 0"));
    }

    let input = Tensor::zeros(&[0, 3]).unwrap().requires_grad(true).unwrap();
    let target = Tensor::from_slice::<i64>(&[]).unwrap();
    let output = input.cross_entropy(&target).unwrap();
    assert!(output.to_vec::<f32>().unwrap()[0].is_nan());

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(1.0f32).unwrap()),
            retain: false,
        })
        .unwrap();

    assert!(input.grad().unwrap().to_vec::<f32>().unwrap().is_empty());

    let input = Tensor::from_slice(&[0.0f32, 1.0, 2.0]).unwrap();
    let target = Tensor::scalar(1i64).unwrap();
    let expected = input
        .cross_entropy(&target)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    for smoothing in [-0.1, f64::NAN] {
        assert_eq!(
            input
                .cross_entropy_with(
                    &target,
                    CrossEntropyOptions::new().with_label_smoothing(smoothing)
                )
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn legacy_nondifferentiable_target_result_has_its_exact_shape_dtype_and_owner() {
    let source = Tensor::from_iter([0.0f32, 1.0, 2.0, -1.0, 0.0, 1.0], &[2, 3]).unwrap();
    let target = Tensor::from_slice(&[0i64, 2]).unwrap();
    let options = CrossEntropyOptions::new();

    let (_, statistics) = source
        .apply_inputs(CrossEntropy(options), &[&target])
        .unwrap();
    use crate::gradtrack::{SavedOrigin, SavedValue};
    let saves = [
        SavedValue::from_value(source.value(), SavedOrigin::input(0)),
        SavedValue::from_value(target.value(), SavedOrigin::input(1)),
        SavedValue::from_value(statistics.value(), SavedOrigin::output(1)),
    ];

    let gradients =
        super::backward::run(options, &saves, &[Tensor::scalar(-0.75f32).unwrap()]).unwrap();

    assert_eq!(gradients.len(), 2);
    assert_eq!(gradients[0].shape(), source.shape());
    assert_eq!(gradients[1].shape(), target.shape());
    assert_eq!(gradients[1].to_vec::<i64>().unwrap(), [0, 0]);
    assert!(
        gradients[1]
            .value()
            .runtime()
            .same_owner(target.value().runtime())
    );
}

#[test]
fn every_actual_cross_entropy_configuration_preserves_losses_and_split_statistics() {
    let runtime = crate::Runtime::builder()
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(4))
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for classes in [1, 7, 15, 16, 17, 1023, 1024, 1025, 8193] {
            let input = Tensor::from_iter(
                (0..classes * 4).map(|index| (index % 23) as f32 * 0.125 - 1.0),
                &[classes, 4],
            )
            .unwrap()
            .transpose(0, 1)
            .unwrap();
            let target = Tensor::from_slice(&[0i64, -100, classes as i64 - 1, 0]).unwrap();

            for reduction in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
                let operation = CrossEntropy(
                    CrossEntropyOptions::new()
                        .with_reduction(reduction)
                        .with_label_smoothing(0.2),
                );
                crate::kernel::verify_multi_output(
                    &runtime,
                    &operation,
                    &[input.clone(), target.clone()],
                );
            }
        }
    });
}

#[test]
fn retained_loss_uses_original_target_snapshot_after_target_rebind() {
    let input = Tensor::from_slice(&[1.0f32, 0.0, -1.0, 2.0, -2.0, 0.5])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let mut target = Tensor::from_slice(&[0i64, 1]).unwrap();

    let loss = input
        .cross_entropy_with(
            &target,
            CrossEntropyOptions::new().with_reduction(LossReduction::None),
        )
        .unwrap();
    let seed = Tensor::from_slice(&[0.5f32, -0.75]).unwrap();

    loss.backward_with(BackwardOptions {
        seed: Some(seed.clone()),
        retain: true,
    })
    .unwrap();

    let previous = input.grad().unwrap().to_vec::<f32>().unwrap();
    input.zero_grad().unwrap();
    target
        .add_(&Tensor::from_slice(&[1i64, 1]).unwrap())
        .unwrap();

    assert_eq!(target.to_vec::<i64>().unwrap(), [1, 2]);

    loss.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), previous);
}

#[test]
fn content_failure_and_unsupported_region_preserve_complete_pair_source() {
    use crate::operation::{FusionBarrier, TensorSpec};
    use crate::plan::Fusion;

    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let descriptor = runtime.catalog().operation_for::<CrossEntropy>().unwrap();
        assert!(descriptor.effects().is_pure());
        assert_eq!(descriptor.fusion_barrier(), FusionBarrier::ContentFailure);
        assert_eq!(
            descriptor.aliases(),
            &[crate::operation::OutputAlias::Fresh; 2]
        );

        for epoch in [0.125f32, -0.375] {
            let input = Tensor::from_iter((0..12).map(|index| index as f32 * epoch - 0.5), &[4, 3])
                .unwrap();
            let target = Tensor::from_slice(&[0i64, 1, -100, 2]).unwrap();
            let specs: Vec<_> = [&input, &target]
                .iter()
                .map(|input| {
                    TensorSpec::new(
                        input.dtype().identity(),
                        input.layout().clone(),
                        input.device().identity(),
                    )
                })
                .collect();

            let mut builder = Fusion::builder(&runtime);
            let logits = builder.input(specs[0].clone()).unwrap();
            let targets = builder.input(specs[1].clone()).unwrap();
            let logits = builder
                .operation(crate::ops::Add, &[logits, logits])
                .unwrap()[0];
            let pair = builder
                .operation(CrossEntropy(CrossEntropyOptions::new()), &[logits, targets])
                .unwrap();
            let loss = builder.operation(crate::ops::Relu, &[pair[0]]).unwrap()[0];
            let source = builder.finish(&[loss, pair[1]]).unwrap();

            let compiled = runtime
                .compile(
                    &source,
                    crate::plan::CompileOptions::new()
                        .limits(crate::plan::CompileLimits {
                            min_elements: 0,
                            ..crate::plan::CompileLimits::DEFAULT
                        })
                        .specialize(crate::plan::Specialization::Exact(specs.into_boxed_slice())),
                )
                .unwrap();
            assert!(compiled.report().unwrap().variants().is_empty());

            let expected = runtime
                .without_fusion(|| source.apply_unfused(&runtime, &[&input, &target]))
                .unwrap();

            let actual = compiled.apply(&[&input, &target]).unwrap();
            assert_eq!(actual.len(), 2);

            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(
                    actual
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    expected
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                );
            }
        }
    });
}

mod direct_rows_tests;
mod dtype_tests;
mod row_tests;
mod vector_tests;
mod weight_tests;
mod zero_tests;
