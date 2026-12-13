//! Independent Jacobians, precision boundaries, requested saves and live layouts.

pub(super) mod configuration;

mod mixed;

use crate::dtype::{Bf16, F16};
use crate::ops::layer_norm::storage::{Float, Storage};
use crate::{BackwardOptions, ErrorKind, Tensor};

fn tensor<E: Storage>(values: &[f64], shape: &[usize]) -> Tensor {
    let values: Vec<_> = values
        .iter()
        .map(|&value| E::compress(E::Float::from_f64(value)))
        .collect();

    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

fn values<E: Storage>(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_vec::<E>()
        .unwrap()
        .into_iter()
        .map(|value| value.expand().to_f64())
        .collect()
}

fn apply(input: &Tensor, [weight, bias]: [Option<&Tensor>; 2], rms: bool) -> Tensor {
    if rms {
        input.rms_norm_eps(&[3], weight, 0.125).unwrap()
    } else {
        input.layer_norm_eps(&[3], weight, bias, 0.125).unwrap()
    }
}

fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
}

fn jacobians<E: Storage>(tolerance: f64) {
    let data = [-3.0, 0.5, 2.0, 4.0, -2.0, 1.0];
    let gains = [-0.5, 1.5, 2.0];
    let seeds = [-0.5, 0.25, 1.0, 1.5, -0.75, 0.125];

    for rms in [false, true] {
        let input = tensor::<E>(&data, &[2, 3]).requires_grad(true).unwrap();
        let weight = tensor::<E>(&gains, &[3]).requires_grad(true).unwrap();
        let bias = tensor::<E>(&[0.25, -1.0, 2.0], &[3])
            .requires_grad(true)
            .unwrap();

        let output = apply(&input, [Some(&weight), Some(&bias)], rms);
        assert_eq!(output.dtype().identity(), E::descriptor().identity());

        output
            .backward_with(BackwardOptions {
                seed: Some(tensor::<E>(&seeds, &[2, 3])),
                retain: false,
            })
            .unwrap();

        let input_gradient = values::<E>(&input.grad().unwrap());
        let weight_gradient = values::<E>(&weight.grad().unwrap());
        let actual = values::<E>(&output);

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
                let expected =
                    unit[index] * gains[index] + if rms { 0.0 } else { [0.25, -1.0, 2.0][index] };

                assert!(close(actual[flat], expected, tolerance));
                let expected_gradient: f64 = (0..3)
                    .map(|column| {
                        let diagonal = if column == index { 1.0 } else { 0.0 };
                        let centering = if rms { 0.0 } else { 1.0 / 3.0 };
                        seeds[row * 3 + column]
                            * gains[column]
                            * inverse
                            * (diagonal - centering - unit[index] * unit[column] / 3.0)
                    })
                    .sum();
                assert!(close(input_gradient[flat], expected_gradient, tolerance));
                assert!(!close(
                    expected_gradient + 1.0,
                    expected_gradient,
                    tolerance
                ));

                expected_weight[index] += seeds[flat] * unit[index];
                expected_bias[index] += seeds[flat];
            }
        }

        for index in 0..3 {
            assert!(close(
                weight_gradient[index],
                expected_weight[index],
                tolerance
            ));
        }

        if !rms {
            let gradient = values::<E>(&bias.grad().unwrap());
            for index in 0..3 {
                assert!(close(gradient[index], expected_bias[index], tolerance));
            }
        }
    }
}

#[test]
fn f64_forward_and_seeded_affine_vjps_match_dense_jacobians() {
    jacobians::<f64>(4e-14);
}

#[test]
fn half_forward_and_seeded_affine_vjps_match_dense_jacobians() {
    jacobians::<F16>(0.002);
    jacobians::<Bf16>(0.02);
}

fn edges<E: Storage>() {
    for rms in [false, true] {
        for shape in [[0, 3], [3, 0]] {
            let input = tensor::<E>(&[], &shape).requires_grad(true).unwrap();
            let weight = tensor::<E>(&vec![1.0; shape[1]], &[shape[1]])
                .requires_grad(true)
                .unwrap();

            let output = if rms {
                input.rms_norm(&[shape[1]], Some(&weight)).unwrap()
            } else {
                input.layer_norm(&[shape[1]], Some(&weight), None).unwrap()
            };

            output
                .backward_with(BackwardOptions {
                    seed: Some(tensor::<E>(&[], &shape)),
                    retain: false,
                })
                .unwrap();

            assert!(values::<E>(&input.grad().unwrap()).is_empty());
            assert_eq!(values::<E>(&weight.grad().unwrap()), vec![0.0; shape[1]]);
        }

        for data in [
            [-0.0, 0.0, 0.0],
            [f64::INFINITY, 1.0, -1.0],
            [f64::NAN, 1.0, -1.0],
        ] {
            let input = tensor::<E>(&data, &[3]);
            let actual = values::<E>(&apply(&input, [None, None], rms));

            if data[0].is_finite() {
                assert!(actual.iter().all(|value| *value == 0.0));
            } else if rms && data[0].is_infinite() {
                assert!(actual[0].is_nan());
                assert_eq!(&actual[1..], &[0.0, -0.0]);
            } else {
                assert!(actual.iter().all(|value| value.is_nan()));
            }
        }
    }

    let input = tensor::<E>(&[2.0], &[1]).requires_grad(true).unwrap();
    let output = input.layer_norm(&[1], None, None).unwrap();
    assert_eq!(values::<E>(&output), [0.0]);

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<E>(&[-1.5], &[1])),
            retain: false,
        })
        .unwrap();

    assert_eq!(values::<E>(&input.grad().unwrap()), [0.0]);
}

#[test]
fn empty_singleton_signed_zero_and_nonfinite_rows_are_initialized() {
    edges::<f64>();
    edges::<F16>();
    edges::<Bf16>();
}

fn layouts<E: Storage>() {
    let data: Vec<_> = (0..35).map(|index| index as f64 * 0.25 - 4.0).collect();
    for rms in [false, true] {
        let input = tensor::<E>(&data, &[7, 5])
            .transpose(0, 1)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let packed = tensor::<E>(&values::<E>(&input), &[5, 7])
            .requires_grad(true)
            .unwrap();

        let gain = tensor::<E>(
            &[
                1.0, 9.0, -2.0, 9.0, 0.25, 9.0, 2.0, 9.0, -0.5, 9.0, 1.0, 9.0, 0.75, 9.0,
            ],
            &[7, 2],
        )
        .select(1, 0)
        .unwrap()
        .requires_grad(true)
        .unwrap();

        let run = |input: &Tensor| {
            if rms {
                input.rms_norm_eps(&[7], Some(&gain), 0.125).unwrap()
            } else {
                input
                    .layer_norm_eps(&[7], Some(&gain), None, 0.125)
                    .unwrap()
            }
        };

        let output = run(&input);
        let expected = run(&packed);
        assert_eq!(values::<E>(&output), values::<E>(&expected));

        let seeds = tensor::<E>(&data, &[7, 5]).transpose(0, 1).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seeds.clone()),
                retain: false,
            })
            .unwrap();

        let gain_gradient = values::<E>(&gain.grad().unwrap());
        gain.zero_grad().unwrap();

        expected
            .backward_with(BackwardOptions {
                seed: Some(seeds),
                retain: false,
            })
            .unwrap();

        assert_eq!(
            values::<E>(&input.grad().unwrap()),
            values::<E>(&packed.grad().unwrap())
        );
        assert_eq!(gain_gradient, values::<E>(&gain.grad().unwrap()));
    }
}

#[test]
fn strided_source_affine_and_cotangent_match_packed_execution() {
    layouts::<f64>();
    layouts::<F16>();
    layouts::<Bf16>();
}

fn requested<E: Storage>() {
    let input = tensor::<E>(&[-1.0, 1.0, -1.0, 1.0], &[2, 2]);
    let weight = tensor::<E>(&[1.0, -0.5], &[2]).requires_grad(true).unwrap();
    let bias = tensor::<E>(&[0.25, 0.5], &[2]).requires_grad(true).unwrap();
    let seed = tensor::<E>(&[-0.5, 0.25, 1.0, -2.0], &[2, 2]);

    let output = input
        .layer_norm_eps(&[2], Some(&weight), Some(&bias), 0.0)
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    assert_eq!(values::<E>(&weight.grad().unwrap()), [-0.5, -1.75]);
    assert_eq!(values::<E>(&bias.grad().unwrap()), [0.5, -1.75]);

    weight.zero_grad().unwrap();
    bias.zero_grad().unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(values::<E>(&weight.grad().unwrap()), [-0.5, -1.75]);

    let bias_only = tensor::<E>(&[0.25, 0.5], &[2]).requires_grad(true).unwrap();
    input
        .layer_norm_eps(&[2], None, Some(&bias_only), 0.0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(tensor::<E>(&[-0.5, 0.25, 1.0, -2.0], &[2, 2])),
            retain: false,
        })
        .unwrap();
    assert_eq!(values::<E>(&bias_only.grad().unwrap()), [0.5, -1.75]);
}

#[test]
fn requested_affine_only_and_retained_vjps_use_unrounded_saves() {
    requested::<f64>();
    requested::<F16>();
    requested::<Bf16>();
}

fn half_accumulation<E: Storage>(rows: usize) {
    let data: Vec<_> = (0..rows).flat_map(|_| [-1.0, 1.0]).collect();
    let input = tensor::<E>(&data, &[rows, 2]);
    let weight = tensor::<E>(&[1.0, 1.0], &[2]).requires_grad(true).unwrap();

    let output = input
        .layer_norm_eps(&[2], Some(&weight), None, 0.0)
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<E>(&vec![1.0; 2 * rows], &[rows, 2])),
            retain: false,
        })
        .unwrap();

    let expected = E::compress(E::Float::from_f64(rows as f64))
        .expand()
        .to_f64();
    assert_eq!(values::<E>(&weight.grad().unwrap()), [-expected, expected]);
}

#[test]
fn half_parameter_gradients_accumulate_in_f32_and_round_once() {
    half_accumulation::<F16>(2051);
    half_accumulation::<Bf16>(259);
}

#[test]
fn half_layer_norm_input_vjp_uses_the_stable_half_saved_inverse() {
    let input = tensor::<F16>(&[0.0; 14], &[2, 7])
        .requires_grad(true)
        .unwrap();
    let weight = tensor::<F16>(&[0.5, 0.75, 1.0, 1.25, 1.5, 0.5, 0.75], &[7]);
    let output = input.layer_norm(&[7], Some(&weight), None).unwrap();

    let seed: Vec<_> = (0..14)
        .map(|index| [-1.0, 0.25, 0.5, -0.75, 1.5][index % 5])
        .collect();

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<F16>(&seed, &[2, 7])),
            retain: false,
        })
        .unwrap();

    assert_eq!(values::<F16>(&input.grad().unwrap())[2], 104.5);
}

#[test]
fn rejects_mixed_dtypes_and_invalid_normalized_shapes() {
    let input = tensor::<f64>(&[1.0, 2.0, 3.0], &[3]);
    let weight = tensor::<F16>(&[1.0, 1.0, 1.0], &[3]);

    assert_eq!(
        input
            .layer_norm(&[3], Some(&weight), None)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        input
            .layer_norm(&[], None, None)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        input
            .layer_norm(&[1, 3], None, None)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        input.rms_norm(&[2], None).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Shape
    );
}

#[test]
fn centered_moments_preserve_large_constants_offsets_and_tiny_inputs() {
    let constant = tensor::<f64>(&[1e300; 3], &[3]);
    assert_eq!(
        values::<f64>(&constant.layer_norm(&[3], None, None).unwrap()),
        [0.0; 3]
    );

    let constant = tensor::<Bf16>(&[3e38; 3], &[3]);
    assert_eq!(
        values::<Bf16>(&constant.layer_norm(&[3], None, None).unwrap()),
        [0.0; 3]
    );

    let input = tensor::<f64>(&[1e12, 1e12 + 0.25], &[2])
        .requires_grad(true)
        .unwrap();
    let output = input.layer_norm_eps(&[2], None, None, 0.0).unwrap();
    assert_eq!(values::<f64>(&output), [-1.0, 1.0]);

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<f64>(&[-0.25, 1.75], &[2])),
            retain: false,
        })
        .unwrap();

    assert_eq!(values::<f64>(&input.grad().unwrap()), [0.0, 0.0]);

    let input = tensor::<f64>(&[f64::from_bits(1), -f64::from_bits(1)], &[2]);
    assert!(
        values::<f64>(&input.layer_norm(&[2], None, None).unwrap())
            .iter()
            .all(|value| value.is_finite())
    );

    let input = Tensor::from_slice(&[F16::from_bits(1), F16::from_bits(0x8001)]).unwrap();
    assert!(
        values::<F16>(&input.layer_norm(&[2], None, None).unwrap())
            .iter()
            .all(|value| value.is_finite())
    );
}
