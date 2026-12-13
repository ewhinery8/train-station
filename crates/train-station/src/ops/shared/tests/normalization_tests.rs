//! Independent small-row Jacobians, precision boundaries and schedule invariance.

use crate::ops::shared::tests::test_support::bits;
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn wide_statistics_preserve_large_offsets_extremes_and_subnormal_inputs() {
    let shifted = Tensor::from_slice(&[1e8f32, 1e8 + 8.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let result = shifted.layer_norm_eps(&[2], None, None, 0.0).unwrap();
    assert_eq!(result.to_vec::<f32>().unwrap(), [-1.0, 1.0]);
    result
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[-0.25f32, 1.75]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(shifted.grad().unwrap().to_vec::<f32>().unwrap(), [0.0, 0.0]);

    let constant = Tensor::from_slice(&[1e38f32; 4]).unwrap();
    assert_eq!(
        constant
            .layer_norm(&[4], None, None)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [0.0; 4]
    );
    for values in [[1e20f32, -1e20], [f32::from_bits(1), -f32::from_bits(1)]] {
        let input = Tensor::from_slice(&values)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = input.rms_norm_eps(&[2], None, 0.0).unwrap();
        assert_eq!(output.to_vec::<f32>().unwrap(), [1.0, -1.0]);
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[1.0f32, -1.0]).unwrap()),
                retain: false,
            })
            .unwrap();
        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [0.0, 0.0]);
    }
}

fn normalized(values: &[f64], rms: bool, epsilon: f64) -> Vec<f64> {
    let count = values.len() as f64;
    let mean = if rms {
        0.0
    } else {
        values.iter().sum::<f64>() / count
    };
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count;
    values
        .iter()
        .map(|value| (value - mean) / (variance + epsilon).sqrt())
        .collect()
}

#[test]
fn signed_seeded_affine_gradients_match_independent_jacobians_and_finite_differences() {
    let values = [-3.0f32, -1.0, 1.0, 3.0];
    let weights = [-0.5f32, 2.0, 1.25, -3.0];
    let seeds = [-0.5f32, 0.125, 0.25, -0.75];
    let epsilon = 0.25;
    for rms in [false, true] {
        let input = Tensor::from_slice(&values)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let weight = Tensor::from_slice(&weights)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let bias = Tensor::from_slice(&[-1.0f32, 0.25, 0.0, 3.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = if rms {
            input.rms_norm_eps(&[4], Some(&weight), epsilon).unwrap()
        } else {
            input
                .layer_norm_eps(&[4], Some(&weight), Some(&bias), epsilon)
                .unwrap()
        };
        let seed = Tensor::from_slice(&seeds).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                retain: true,
            })
            .unwrap();

        let gradient = input.grad().unwrap().to_vec::<f32>().unwrap();
        let normalized_values = normalized(&values.map(f64::from), rms, epsilon);
        let inverse = 1.0 / (5.0f64 + epsilon).sqrt();

        for index in 0..4 {
            let jacobian: f64 = (0..4)
                .map(|output| {
                    let diagonal = f64::from(index == output);
                    let centering = if rms { 0.0 } else { 0.25 };
                    let entry = inverse
                        * (diagonal
                            - centering
                            - normalized_values[index] * normalized_values[output] * 0.25);
                    f64::from(seeds[output]) * f64::from(weights[output]) * entry
                })
                .sum();

            assert!(
                (f64::from(gradient[index]) - jacobian).abs()
                    <= 2.0 * f64::from(f32::EPSILON) * jacobian.abs().max(1.0)
            );

            let objective = |delta: f64| {
                let mut perturbed = values.map(f64::from);
                perturbed[index] += delta;
                normalized(&perturbed, rms, epsilon)
                    .iter()
                    .enumerate()
                    .map(|(output, &value)| {
                        value * f64::from(seeds[output]) * f64::from(weights[output])
                    })
                    .sum::<f64>()
            };

            let step = 1.0 / 1024.0;
            let difference = |step: f64| (objective(step) - objective(-step)) / (2.0 * step);
            let richardson = (4.0 * difference(step / 2.0) - difference(step)) / 3.0;

            assert!(
                (f64::from(gradient[index]) - richardson).abs()
                    <= 2.0 * f64::from(f32::EPSILON) * richardson.abs().max(1.0)
            );
        }

        let expected_weight: Vec<_> = normalized_values
            .iter()
            .zip(seeds)
            .map(|(&value, seed)| (f64::from(value as f32) * f64::from(seed)) as f32)
            .collect();
        assert_eq!(
            weight.grad().unwrap().to_vec::<f32>().unwrap(),
            expected_weight
        );

        if !rms {
            assert_eq!(bias.grad().unwrap().to_vec::<f32>().unwrap(), seeds);
        }

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec::<f32>().unwrap(),
            gradient.iter().map(|value| value * 2.0).collect::<Vec<_>>()
        );
    }
}

#[test]
fn empty_rows_strided_inputs_and_affine_only_demand_initialize_complete_gradients() {
    for shape in [[3, 0], [0, 3]] {
        let input = Tensor::zeros(&shape).unwrap().requires_grad(true).unwrap();
        let weight = Tensor::zeros(&[shape[1]])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = input.layer_norm(&[shape[1]], Some(&weight), None).unwrap();
        assert!(output.to_vec::<f32>().unwrap().is_empty());

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::zeros(&shape).unwrap()),
                retain: false,
            })
            .unwrap();

        assert!(input.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
        assert_eq!(
            weight.grad().unwrap().to_vec::<f32>().unwrap(),
            vec![0.0; shape[1]]
        );
    }

    let source = Tensor::from_iter((0..12).map(|value| value as f32 - 5.0), &[4, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let packed = source.contiguous().unwrap();
    let weight = Tensor::from_slice(&[1.0f32, 9.0, -2.0, 9.0, 3.0, 9.0, -4.0, 9.0])
        .unwrap()
        .reshape(&[4, 2])
        .unwrap()
        .select(1, 0)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let bias = Tensor::zeros(&[4]).unwrap().requires_grad(true).unwrap();

    let output = source.layer_norm(&[4], Some(&weight), Some(&bias)).unwrap();
    let expected = packed.layer_norm(&[4], Some(&weight), Some(&bias)).unwrap();
    assert_eq!(bits(&output), bits(&expected));

    let seed = Tensor::from_iter(
        (0..12).map(|value| (value % 7) as f32 * 0.25 - 0.5),
        &[4, 3],
    )
    .unwrap()
    .transpose(0, 1)
    .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: false,
        })
        .unwrap();

    let actual_weight = bits(&weight.grad().unwrap());
    let actual_bias = bits(&bias.grad().unwrap());
    weight.zero_grad().unwrap();
    bias.zero_grad().unwrap();

    expected
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(bits(&weight.grad().unwrap()), actual_weight);
    assert_eq!(bits(&bias.grad().unwrap()), actual_bias);
}

#[test]
fn packed_isa_and_tree_boundaries_are_bitwise_invariant() {
    for extent in [1, 3, 4, 7, 8, 9, 15, 16, 17, 511, 512, 513, 1025] {
        let mut reference = None;
        for features in [
            CpuFeatures::NONE,
            CpuFeatures::NONE.with_sse2(true),
            CpuFeatures::ALL,
        ] {
            let runtime = Runtime::builder()
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let result = runtime.enter(|| {
                let input = Tensor::from_iter(
                    (0..extent * 3).map(|value| (value % 19) as f32 * 0.125 - 0.75),
                    &[3, extent],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();

                let output = input.layer_norm(&[extent], None, None).unwrap();
                let forward = bits(&output);

                output
                    .backward_with(BackwardOptions {
                        seed: Some(
                            Tensor::from_iter(
                                (0..extent * 3).map(|value| (value % 13) as f32 * 0.25 - 1.0),
                                &[3, extent],
                            )
                            .unwrap(),
                        ),
                        retain: false,
                    })
                    .unwrap();

                (forward, bits(&input.grad().unwrap()))
            });

            if let Some(reference) = &reference {
                assert_eq!(&result, reference);
            } else {
                reference = Some(result);
            }
        }
    }
}

#[test]
fn every_actual_normalization_configuration_preserves_values_and_wide_saves() {
    use crate::ops::shared::normalization::{Normalization, NormalizationKind};

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for extent in [0, 1, 7, 15, 16, 17, 511, 512, 513, 1025, 4097] {
            let input = Tensor::from_iter(
                (0..4 * extent).map(|index| (index % 19) as f32 * 0.125 - 0.75),
                &[extent, 4],
            )
            .unwrap()
            .transpose(0, 1)
            .unwrap();
            let weight = Tensor::from_iter(
                (0..extent * 2).map(|index| (index % 7) as f32 * 0.25 - 0.5),
                &[extent, 2],
            )
            .unwrap()
            .select(1, 0)
            .unwrap();
            let bias = Tensor::from_iter(
                (0..extent).map(|index| (index % 3) as f32 * 0.25),
                &[extent],
            )
            .unwrap();

            let layer = crate::ops::layer_norm::LayerNorm(
                Normalization::new(NormalizationKind::Layer, &[extent], (true, true, 1e-5))
                    .unwrap(),
            );

            let packed_input = input.contiguous().unwrap();
            let packed_weight = weight.contiguous().unwrap();
            crate::kernel::verify_multi_output(
                &runtime,
                &layer,
                &[input.clone(), weight.clone(), bias.clone()],
            );
            crate::kernel::verify_multi_output(
                &runtime,
                &layer,
                &[packed_input.clone(), packed_weight.clone(), bias],
            );

            let rms = crate::ops::rms_norm::RmsNorm(
                Normalization::new(NormalizationKind::Rms, &[extent], (true, false, 1e-5)).unwrap(),
            );
            crate::kernel::verify_multi_output(&runtime, &rms, &[input, weight]);
            crate::kernel::verify_multi_output(&runtime, &rms, &[packed_input, packed_weight]);
        }
    });
}

#[test]
fn empty_normalizations_keep_no_auxiliary_rows_or_unrepresentable_row_products() {
    let huge = usize::MAX / 16;
    for normalized in [&[0usize][..], &[huge, huge, 0][..]] {
        let input = Tensor::zeros(&[huge, huge, 0])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        for rms in [false, true] {
            let result = if rms {
                input.rms_norm(normalized, None)
            } else {
                input.layer_norm(normalized, None, None)
            }
            .unwrap();

            assert!(result.to_vec::<f32>().unwrap().is_empty());
            result
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::zeros(result.shape()).unwrap()),
                    retain: false,
                })
                .unwrap();

            assert!(input.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
            input.zero_grad().unwrap();
        }
    }

    let input = Tensor::zeros(&[0, 5]).unwrap().requires_grad(true).unwrap();
    let weight = Tensor::ones(&[5]).unwrap().requires_grad(true).unwrap();
    let bias = Tensor::ones(&[5]).unwrap().requires_grad(true).unwrap();
    let result = input.layer_norm(&[5], Some(&weight), Some(&bias)).unwrap();
    result
        .backward_with(BackwardOptions {
            seed: Some(Tensor::zeros(result.shape()).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(weight.grad().unwrap().to_vec::<f32>().unwrap(), [0.0; 5]);
    assert_eq!(bias.grad().unwrap().to_vec::<f32>().unwrap(), [0.0; 5]);
}

#[test]
fn spilled_normalized_shape_retains_attributes_across_changing_inputs() {
    let shape = [1, 1, 1, 1, 1, 1, 1, 1, 5];
    for values in [[1.0f32, 2.0, 4.0, 8.0, 16.0], [-2.0, 3.0, 7.0, -11.0, 5.0]] {
        let input = Tensor::from_slice(&values)
            .unwrap()
            .reshape(&shape)
            .unwrap();
        let expected = normalized(&values.map(f64::from), false, 0.0);

        for (actual, expected) in input
            .layer_norm_eps(&shape, None, None, 0.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .zip(expected)
        {
            assert!(
                (f64::from(actual) - expected).abs()
                    <= f64::from(f32::EPSILON) * expected.abs().max(1.0)
            );
        }
    }
}

#[test]
fn retained_normalization_uses_original_input_and_affine_snapshots_after_rebinds() {
    for track_input in [false, true] {
        let mut input = Tensor::from_slice(&[-3.0f32, -1.0, 1.0, 3.0])
            .unwrap()
            .requires_grad(track_input)
            .unwrap();
        let mut weight = Tensor::from_slice(&[0.5f32, -0.75, 1.25, 2.0])
            .unwrap()
            .requires_grad(!track_input)
            .unwrap();

        let tracked = if track_input {
            input.clone()
        } else {
            weight.clone()
        };

        let output = input
            .layer_norm_eps(&[4], Some(&weight), None, 0.125)
            .unwrap();

        let seed = Tensor::from_slice(&[-0.5f32, 1.25, 0.75, -0.125]).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                retain: true,
            })
            .unwrap();

        let previous = bits(&tracked.grad().unwrap());
        tracked.zero_grad().unwrap();

        if track_input {
            weight
                .add_(&Tensor::from_slice(&[0.5f32, 2.0, -1.0, 0.25]).unwrap())
                .unwrap();
        } else {
            input
                .add_(&Tensor::from_slice(&[1.0f32, -2.0, 4.0, -0.5]).unwrap())
                .unwrap();
        }

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert_eq!(bits(&tracked.grad().unwrap()), previous);
    }
}
