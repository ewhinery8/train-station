//! Mixed affine precision, requested gradients, and bias-only CPU behavior.

use super::{apply, close, tensor, values};
use crate::dtype::{Bf16, F16};
use crate::ops::layer_norm::storage::Storage;
use crate::{BackwardOptions, ErrorKind, Tensor};

fn mixed_affine_jacobians<E: Storage>(tolerance: f64) {
    let data = [-3.0, 0.5, 2.0, 4.0, -2.0, 1.0];
    let gains = [-0.500_13, 1.501_6, 2.003_1];
    let shifts = [0.250_06, -1.000_6, 2.001_1];
    let seeds = [-0.5, 0.25, 1.0, 1.5, -0.75, 0.125];

    for (rms, has_bias) in [(false, false), (false, true), (true, false)] {
        let all = if has_bias { 7 } else { 3 };
        for demand in [1, 2, all & 4, all].into_iter().filter(|&bits| bits != 0) {
            let input = tensor::<E>(&data, &[2, 3])
                .requires_grad(demand & 1 != 0)
                .unwrap();
            let weight = tensor::<f32>(&gains, &[3])
                .requires_grad(demand & 2 != 0)
                .unwrap();
            let bias = has_bias.then(|| {
                tensor::<f32>(&shifts, &[3])
                    .requires_grad(demand & 4 != 0)
                    .unwrap()
            });
            let output = apply(&input, [Some(&weight), bias.as_ref()], rms);
            let actual = values::<E>(&output);
            output
                .backward_with(BackwardOptions {
                    seed: Some(tensor::<E>(&seeds, &[2, 3])),
                    retain: false,
                })
                .unwrap();

            let input_gradient = input.grad().as_ref().map(values::<E>);
            let weight_gradient = weight.grad().as_ref().map(values::<f32>);
            let bias_gradient = bias
                .as_ref()
                .and_then(Tensor::grad)
                .as_ref()
                .map(values::<f32>);
            assert_eq!(input_gradient.is_some(), demand & 1 != 0);
            assert_eq!(weight_gradient.is_some(), demand & 2 != 0);
            assert_eq!(bias_gradient.is_some(), demand & 4 != 0);

            let mut expected_weight = [0.0; 3];
            let mut expected_bias = [0.0; 3];

            for row in 0..2 {
                let source = &data[3 * row..3 * row + 3];
                let mean = if rms {
                    0.0
                } else {
                    source.iter().sum::<f64>() / 3.0
                };
                let variance = source
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / 3.0;
                let inverse = 1.0 / (variance + 0.125).sqrt();
                let unit: Vec<_> = source
                    .iter()
                    .map(|value| (value - mean) * inverse)
                    .collect();

                for index in 0..3 {
                    let flat = row * 3 + index;
                    let shift = if has_bias { shifts[index] } else { 0.0 };
                    assert!(close(
                        actual[flat],
                        unit[index] * gains[index] + shift,
                        tolerance
                    ));

                    if let Some(gradient) = &input_gradient {
                        let expected: f64 = (0..3)
                            .map(|column| {
                                let diagonal = f64::from(column == index);
                                let centering = if rms { 0.0 } else { 1.0 / 3.0 };
                                seeds[row * 3 + column]
                                    * gains[column]
                                    * inverse
                                    * (diagonal - centering - unit[index] * unit[column] / 3.0)
                            })
                            .sum();
                        assert!(close(gradient[flat], expected, tolerance));
                    }

                    expected_weight[index] += seeds[flat] * unit[index];
                    expected_bias[index] += seeds[flat];
                }
            }

            if let Some(gradient) = weight_gradient {
                for (actual, expected) in gradient.into_iter().zip(expected_weight) {
                    assert!(close(actual, expected, 4.0 * f64::from(f32::EPSILON)));
                }
            }
            if let Some(gradient) = bias_gradient {
                assert_eq!(gradient, expected_bias);
            }
        }
    }
}

fn affine_cancellation<E: Storage>() {
    let input = tensor::<E>(&[-1.0, 1.0], &[2]);
    let step = 1.0 / 4096.0;
    let weight = tensor::<f32>(&[1.0 + step; 2], &[2]);
    let bias = tensor::<f32>(&[1.0, -1.0], &[2]);
    let output = input
        .layer_norm_eps(&[2], Some(&weight), Some(&bias), 0.0)
        .unwrap();
    assert_eq!(values::<E>(&output), [-step, step]);
}

#[test]
fn mixed_half_affine_keeps_f32_precision_through_output_store() {
    affine_cancellation::<F16>();
    affine_cancellation::<Bf16>();
}

#[test]
fn mixed_half_forward_and_seeded_vjps_use_each_operands_dtype() {
    mixed_affine_jacobians::<F16>(0.0005);
    mixed_affine_jacobians::<Bf16>(0.004);
}

fn mixed_bias_only<E: Storage>() {
    for (input_tracked, bias_tracked) in [(true, false), (false, true), (true, true)] {
        let input = tensor::<E>(&[-1.0, 1.0], &[2])
            .requires_grad(input_tracked)
            .unwrap();
        let bias = tensor::<f32>(&[0.25, -0.5], &[2])
            .requires_grad(bias_tracked)
            .unwrap();
        let output = input.layer_norm_eps(&[2], None, Some(&bias), 0.0).unwrap();
        assert_eq!(values::<E>(&output), [-0.75, 0.5]);

        let error = output
            .backward_with(BackwardOptions {
                seed: Some(tensor::<E>(&[0.25, -0.75], &[2])),
                retain: false,
            })
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        assert!(input.grad().is_none() && bias.grad().is_none());
    }

    let input = tensor::<E>(&[], &[2, 0]).requires_grad(true).unwrap();
    let bias = tensor::<f32>(&[], &[0]);
    let output = input.layer_norm(&[0], None, Some(&bias)).unwrap();
    assert!(values::<E>(&output).is_empty());
    assert_eq!(
        output
            .backward_with(BackwardOptions::new().with_seed(tensor::<E>(&[], &[2, 0])))
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    let input = tensor::<E>(&[], &[0, 2]).requires_grad(true).unwrap();
    let bias = tensor::<f32>(&[0.25, -0.5], &[2])
        .requires_grad(true)
        .unwrap();
    input
        .layer_norm(&[2], None, Some(&bias))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(tensor::<E>(&[], &[0, 2])),
            retain: false,
        })
        .unwrap();
    assert!(values::<E>(&input.grad().unwrap()).is_empty());
    assert_eq!(values::<f32>(&bias.grad().unwrap()), [0.0; 2]);
}

#[test]
fn mixed_half_bias_only_forward_and_backward_refusal_match_cpu_reference() {
    mixed_bias_only::<F16>();
    mixed_bias_only::<Bf16>();
}

#[test]
fn mixed_half_layer_norm_rejects_conflicting_affine_dtypes() {
    let input = tensor::<F16>(&[1.0, -1.0], &[2]);
    let half = tensor::<F16>(&[1.0, 1.0], &[2]);
    let float = tensor::<f32>(&[1.0, 1.0], &[2]);
    let brain = tensor::<Bf16>(&[1.0, 1.0], &[2]);
    for (weight, bias) in [(&half, &float), (&float, &half), (&brain, &brain)] {
        assert_eq!(
            input
                .layer_norm(&[2], Some(weight), Some(bias))
                .unwrap_err()
                .kind(),
            ErrorKind::Dtype
        );
    }
}
