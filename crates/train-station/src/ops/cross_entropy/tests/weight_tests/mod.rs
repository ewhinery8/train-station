//! Class weights, Byte targets and probability targets against an independent f64 oracle.

use crate::ops::cross_entropy::kernels::typed_float::{Float, Storage};
use crate::ops::cross_entropy::{CrossEntropyOptions, LossReduction};
use crate::{BackwardOptions, ErrorKind, Tensor, TensorError};

const ROWS: usize = 3;
const CLASSES: usize = 4;
const REDUCTIONS: [LossReduction; 3] =
    [LossReduction::None, LossReduction::Sum, LossReduction::Mean];
const LOGITS: [f64; ROWS * CLASSES] = [
    1.0, -2.0, 0.5, 3.0, -0.5, 2.0, 4.0, 1.0, -3.0, 2.0, 0.0, -1.0,
];
const WEIGHTS: [f64; CLASSES] = [0.5, 2.0, 1.0, 0.25];
const PROBABILITIES: [f64; ROWS * CLASSES] = [
    0.125, 0.25, 0.375, 0.25, 0.0, 0.0, 1.0, 0.0, 0.25, 0.25, 0.25, 0.25,
];

enum Kind {
    /// Class indices; `bytes` stores them as Byte instead of I64.
    Index {
        targets: Vec<i64>,
        ignore: i64,
        bytes: bool,
    },
    Probability,
}

fn encode<S: Storage>(value: f64) -> S {
    S::narrow(S::Float::from_f64(value))
}

fn tensor<S: Storage>(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(encode::<S>), shape).unwrap()
}

fn numbers<S: Storage>(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_vec::<S>()
        .unwrap()
        .into_iter()
        .map(|value| value.widen().to_f64())
        .collect()
}

fn target_tensor<S: Storage>(kind: &Kind) -> Tensor {
    match kind {
        Kind::Index {
            targets,
            bytes: false,
            ..
        } => Tensor::from_slice(targets).unwrap(),
        Kind::Index { targets, .. } => {
            let narrow: Vec<u8> = targets.iter().map(|&target| target as u8).collect();
            Tensor::from_slice(&narrow).unwrap()
        }
        Kind::Probability => tensor::<S>(&PROBABILITIES, &[ROWS, CLASSES]),
    }
}

fn options(kind: &Kind, reduction: LossReduction, smoothing: f64) -> CrossEntropyOptions {
    let options = CrossEntropyOptions::new()
        .with_reduction(reduction)
        .with_label_smoothing(smoothing);
    match kind {
        Kind::Index { ignore, .. } => options.with_ignore_index(*ignore),
        Kind::Probability => options,
    }
}

fn log_softmax(row: &[f64]) -> Vec<f64> {
    let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = row.iter().map(|value| (value - maximum).exp()).sum();
    row.iter()
        .map(|value| value - maximum - total.ln())
        .collect()
}

/// Per-row loss, per-row logits gradient of that loss and the mean denominator.
fn oracle(kind: &Kind, weights: Option<&[f64]>, smoothing: f64) -> (Vec<f64>, Vec<Vec<f64>>, f64) {
    let weight = |class: usize| weights.map_or(1.0, |weights| weights[class]);
    let total_weight: f64 = (0..CLASSES).map(weight).sum();
    let alpha = 1.0 - smoothing;
    let beta = smoothing / CLASSES as f64;
    let mut losses = Vec::new();
    let mut gradients = Vec::new();
    let mut divisor = 0.0;

    for row in 0..ROWS {
        let logits = &LOGITS[row * CLASSES..(row + 1) * CLASSES];
        let log_probabilities = log_softmax(logits);
        let probabilities: Vec<f64> = log_probabilities.iter().map(|value| value.exp()).collect();

        match kind {
            Kind::Index {
                targets, ignore, ..
            } => {
                let target = targets[row];
                if target == *ignore {
                    losses.push(0.0);
                    gradients.push(vec![0.0; CLASSES]);
                    continue;
                }
                let target = target as usize;
                divisor += weight(target);
                let nll = -weight(target) * log_probabilities[target];
                let smooth: f64 = (0..CLASSES)
                    .map(|class| -weight(class) * log_probabilities[class])
                    .sum();
                losses.push(alpha * nll + beta * smooth);
                let scale = alpha * weight(target) + beta * total_weight;
                gradients.push(
                    (0..CLASSES)
                        .map(|class| {
                            let onehot = if class == target {
                                alpha * weight(target)
                            } else {
                                0.0
                            };
                            probabilities[class] * scale - (onehot + beta * weight(class))
                        })
                        .collect(),
                );
            }
            Kind::Probability => {
                let target = |class: usize| {
                    let probability = PROBABILITIES[row * CLASSES + class];
                    if smoothing > 0.0 {
                        probability * alpha + beta
                    } else {
                        probability
                    }
                };
                divisor += 1.0;
                losses.push(
                    -(0..CLASSES)
                        .map(|class| target(class) * weight(class) * log_probabilities[class])
                        .sum::<f64>(),
                );
                let scale: f64 = (0..CLASSES)
                    .map(|class| target(class) * weight(class))
                    .sum();
                gradients.push(
                    (0..CLASSES)
                        .map(|class| probabilities[class] * scale - target(class) * weight(class))
                        .collect(),
                );
            }
        }
    }

    (losses, gradients, divisor)
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{actual} != {expected}"
        );
    }
}

fn loss(
    logits: &Tensor,
    (target, weight): (&Tensor, Option<&Tensor>),
    options: CrossEntropyOptions,
) -> Result<Tensor, TensorError> {
    match weight {
        Some(weight) => logits.cross_entropy_weighted_with(target, weight, options),
        None => logits.cross_entropy_with(target, options),
    }
}

fn check<S: Storage>(kind: &Kind, weights: Option<&[f64]>, bounds: (f64, f64)) {
    let (smoothing, tolerance) = bounds;
    let (losses, row_gradients, divisor) = oracle(kind, weights, smoothing);

    for reduction in REDUCTIONS {
        let logits = tensor::<S>(&LOGITS, &[ROWS, CLASSES])
            .requires_grad(true)
            .unwrap();
        let probability = matches!(kind, Kind::Probability);
        let target = target_tensor::<S>(kind).requires_grad(probability).unwrap();
        let weight = weights.map(|weights| {
            tensor::<S>(weights, &[CLASSES])
                .requires_grad(probability)
                .unwrap()
        });
        let output = loss(
            &logits,
            (&target, weight.as_ref()),
            options(kind, reduction, smoothing),
        )
        .unwrap();

        let total: f64 = losses.iter().sum();
        let seeds: Vec<f64> = match reduction {
            LossReduction::None => vec![0.5, -0.75, 1.25],
            _ => vec![-0.75],
        };
        let expected_loss = match reduction {
            LossReduction::None => losses.clone(),
            LossReduction::Sum => vec![total],
            LossReduction::Mean => vec![total / divisor],
        };
        assert_close(&numbers::<S>(&output), &expected_loss, tolerance);

        output
            .backward_with(BackwardOptions {
                seed: Some(tensor::<S>(&seeds, output.shape())),
                retain: false,
            })
            .unwrap();
        let expected_gradient: Vec<f64> = row_gradients
            .iter()
            .enumerate()
            .flat_map(|(row, gradient)| {
                let seed = if reduction == LossReduction::None {
                    seeds[row]
                } else {
                    seeds[0]
                };
                let scale = if reduction == LossReduction::Mean {
                    seed / divisor
                } else {
                    seed
                };
                gradient.iter().map(move |value| value * scale)
            })
            .collect();

        assert_close(
            &numbers::<S>(&logits.grad().unwrap()),
            &expected_gradient,
            tolerance,
        );

        if probability {
            let (target_gradient, weight_gradient) =
                probability_tests::oracle(weights, smoothing, (reduction, &seeds));
            assert_close(
                &numbers::<S>(&target.grad().unwrap()),
                &target_gradient,
                tolerance,
            );
            if let Some(weight) = &weight {
                assert_close(
                    &numbers::<S>(&weight.grad().unwrap()),
                    &weight_gradient,
                    tolerance,
                );
            }
        }
    }
}

fn index_kind(bytes: bool) -> Kind {
    if bytes {
        Kind::Index {
            targets: vec![1, 255, 3],
            ignore: 255,
            bytes,
        }
    } else {
        Kind::Index {
            targets: vec![1, -100, 3],
            ignore: -100,
            bytes,
        }
    }
}

#[test]
fn class_weights_match_the_weighted_oracle_for_every_reduction_and_smoothing() {
    for smoothing in [0.0, 0.2, 1.0] {
        let kind = index_kind(false);
        check::<f64>(&kind, Some(&WEIGHTS), (smoothing, 1e-12));
        check::<f32>(&kind, Some(&WEIGHTS), (smoothing, 2e-5));
    }
}

#[test]
fn byte_targets_match_the_oracle_with_and_without_weights() {
    for smoothing in [0.0, 0.3] {
        let kind = index_kind(true);
        for weights in [None, Some(&WEIGHTS[..])] {
            check::<f64>(&kind, weights, (smoothing, 1e-12));
            check::<f32>(&kind, weights, (smoothing, 2e-5));
        }
    }
}

#[test]
fn probability_targets_match_the_oracle_with_weights_and_smoothing() {
    for smoothing in [0.0, 0.3, 1.0] {
        for weights in [None, Some(&WEIGHTS[..])] {
            check::<f64>(&Kind::Probability, weights, (smoothing, 1e-12));
            check::<f32>(&Kind::Probability, weights, (smoothing, 2e-5));
            check::<crate::F16>(&Kind::Probability, weights, (smoothing, 1e-2));
            check::<crate::Bf16>(&Kind::Probability, weights, (smoothing, 0.016));
        }
    }
}

#[test]
fn byte_and_i64_targets_give_identical_weighted_bits() {
    let logits = tensor::<f32>(&LOGITS, &[ROWS, CLASSES]);
    let weight = tensor::<f32>(&WEIGHTS, &[CLASSES]);
    let wide = Tensor::from_slice(&[1i64, 2, 3]).unwrap();
    let narrow = Tensor::from_slice(&[1u8, 2, 3]).unwrap();

    for reduction in REDUCTIONS {
        let options = CrossEntropyOptions::new()
            .with_reduction(reduction)
            .with_label_smoothing(0.1);
        let bits = |target: &Tensor| -> Vec<u32> {
            logits
                .cross_entropy_weighted_with(target, &weight, options)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(bits(&wide), bits(&narrow));
    }
}

#[test]
fn byte_target_outside_the_classes_fails_when_the_loss_is_read() {
    let logits = tensor::<f32>(&LOGITS, &[ROWS, CLASSES]);
    let target = Tensor::from_slice(&[1u8, 4, 0]).unwrap();
    let loss = logits.cross_entropy(&target).unwrap();
    assert_eq!(loss.to_vec::<f32>().unwrap_err().kind(), ErrorKind::Index);
}

#[test]
fn ignored_and_zero_weight_targets_leave_no_mean_denominator() {
    let logits = tensor::<f32>(&LOGITS, &[ROWS, CLASSES]);
    let weight = tensor::<f32>(&WEIGHTS, &[CLASSES]);
    let ignored = Tensor::from_slice(&[-100i64; ROWS]).unwrap();
    let nothing = logits
        .cross_entropy_weighted_with(&ignored, &weight, CrossEntropyOptions::new())
        .unwrap();
    assert!(nothing.to_vec::<f32>().unwrap()[0].is_nan());

    let zeros = tensor::<f32>(&[0.0; CLASSES], &[CLASSES]);
    let targets = Tensor::from_slice(&[0i64, 1, 2]).unwrap();
    let weightless = logits
        .cross_entropy_weighted_with(&targets, &zeros, CrossEntropyOptions::new())
        .unwrap();
    assert!(weightless.to_vec::<f32>().unwrap()[0].is_nan());
}

#[test]
fn an_empty_class_axis_sums_to_zero_and_has_no_mean() {
    let logits = Tensor::zeros(&[2, 0]).unwrap();
    let target = Tensor::zeros(&[2, 0]).unwrap();
    let mean = logits.cross_entropy(&target).unwrap();
    assert!(mean.to_vec::<f32>().unwrap()[0].is_nan());

    let sum = logits
        .cross_entropy_with(
            &target,
            CrossEntropyOptions::new().with_reduction(LossReduction::Sum),
        )
        .unwrap();
    assert_eq!(sum.to_vec::<f32>().unwrap(), [0.0]);

    let rows = logits
        .cross_entropy_with(
            &target,
            CrossEntropyOptions::new().with_reduction(LossReduction::None),
        )
        .unwrap();
    assert_eq!(rows.to_vec::<f32>().unwrap(), [0.0, 0.0]);
}

#[test]
fn empty_probability_batch_has_no_mean_and_a_zero_sum() {
    let logits = Tensor::zeros(&[0, CLASSES]).unwrap();
    let target = Tensor::zeros(&[0, CLASSES]).unwrap();
    let mean = logits.cross_entropy(&target).unwrap();
    assert!(mean.to_vec::<f32>().unwrap()[0].is_nan());

    let sum = logits
        .cross_entropy_with(
            &target,
            CrossEntropyOptions::new().with_reduction(LossReduction::Sum),
        )
        .unwrap();
    assert_eq!(sum.to_vec::<f32>().unwrap(), [0.0]);
}

#[test]
fn weight_and_target_operands_are_refused_by_kind() {
    let kind = |result: Result<Tensor, TensorError>| result.map(|_| ()).unwrap_err().kind();
    let logits = tensor::<f32>(&LOGITS, &[ROWS, CLASSES]);
    let target = Tensor::from_slice(&[0i64, 1, 2]).unwrap();
    let options = CrossEntropyOptions::new();

    let short = tensor::<f32>(&[1.0, 2.0, 3.0], &[3]);
    let matrix = tensor::<f32>(&WEIGHTS, &[1, CLASSES]);
    let doubles = tensor::<f64>(&WEIGHTS, &[CLASSES]);
    assert_eq!(
        kind(logits.cross_entropy_weighted_with(&target, &short, options)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(logits.cross_entropy_weighted_with(&target, &matrix, options)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(logits.cross_entropy_weighted_with(&target, &doubles, options)),
        ErrorKind::Dtype
    );

    // A probability target needs a negative ignored index and the logits dtype.
    let probabilities = tensor::<f32>(&PROBABILITIES, &[ROWS, CLASSES]);
    assert_eq!(
        kind(logits.cross_entropy_with(&probabilities, options.with_ignore_index(0))),
        ErrorKind::Index
    );
    let double_probabilities = tensor::<f64>(&PROBABILITIES, &[ROWS, CLASSES]);
    assert_eq!(
        kind(logits.cross_entropy_with(&double_probabilities, options)),
        ErrorKind::Dtype
    );
    // A floating target of another shape is read as class indices, whose dtype is refused.
    let floats = tensor::<f32>(&[0.0, 1.0, 2.0], &[ROWS]);
    assert_eq!(
        kind(logits.cross_entropy_with(&floats, options)),
        ErrorKind::Dtype
    );
    logits.cross_entropy_with(&probabilities, options).unwrap();
}

#[test]
fn weighted_and_probability_bits_match_forced_scalar_sse_avx2_and_worker_limits() {
    configuration_tests::check();
}

mod configuration_tests;

mod probability_tests;
