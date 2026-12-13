//! Critical convolution geometry, adjoint and bounded-panel invariants.
pub(super) mod complex_tests;
pub(super) mod dtype;
pub(super) mod gradient;

use super::{ConvOptions, ConvPadding};
use crate::kernel::DispatchMode;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

pub(super) fn values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
        .collect()
}

pub(super) fn tensor(shape: &[usize]) -> Tensor {
    Tensor::from_iter(values(shape.iter().product()), shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

#[test]
fn zero_spatial_extent_requires_empty_batch_or_channels_and_sufficient_padding() {
    let padded = ConvOptions {
        padding: ConvPadding::Zeros([2, 2]),
        ..Default::default()
    };
    for (input_shape, weight_shape, output_shape) in [
        ([0, 3, 0, 5], [4, 3, 3, 3], [0, 4, 2, 7]),
        ([2, 0, 5, 0], [4, 0, 3, 3], [2, 0, 7, 2]),
        ([0, 3, 0, 0], [4, 3, 3, 3], [0, 4, 2, 2]),
    ] {
        let input = tensor(&input_shape);
        let weight = tensor(&weight_shape);

        let output = input.conv2d(&weight, None, padded).unwrap();

        assert_eq!(output.shape(), &output_shape);
        assert!(output.to_vec::<f32>().unwrap().is_empty());

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::zeros(&output_shape).unwrap()),
                ..Default::default()
            })
            .unwrap();

        let input_gradient = input.grad().unwrap();
        assert_eq!(input_gradient.shape(), &input_shape);
        assert!(input_gradient.to_vec::<f32>().unwrap().is_empty());
        assert!(
            weight
                .grad()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == 0.0)
        );
        assert_eq!(
            input
                .conv2d(&weight, None, ConvOptions::default())
                .map(|_| ())
                .unwrap_err()
                .kind(),
            crate::ErrorKind::Shape
        );
    }

    assert_eq!(
        tensor(&[2, 3, 0, 5])
            .conv2d(&tensor(&[4, 3, 3, 3]), None, padded)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        crate::ErrorKind::Shape
    );
}

#[test]
fn conv1d_grouped_seeded_adjoint_and_unbatched() {
    let input = Tensor::from_iter([1f32, 2., 3., 4., 5., 6.], &[1, 2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_iter([2f32, 3., 4., 5.], &[2, 1, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let bias = Tensor::from_slice(&[1f32, -1.])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let options = ConvOptions {
        groups: 2,
        ..ConvOptions::default()
    };

    let output = input.conv1d(&weight, Some(&bias), options).unwrap();
    assert_eq!(output.to_vec::<f32>().unwrap(), [9., 14., 40., 49.]);

    let seed = Tensor::from_iter([1f32, -2., 3., -4.], &[1, 2, 2]).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        [2., -1., -6., 12., -1., -20.]
    );
    assert_eq!(
        weight.grad().unwrap().to_vec::<f32>().unwrap(),
        [-3., -4., -8., -9.]
    );
    assert_eq!(bias.grad().unwrap().to_vec::<f32>().unwrap(), [-1., -1.]);

    assert_eq!(
        input
            .squeeze(Some(0))
            .unwrap()
            .conv1d(&weight, None, options)
            .unwrap()
            .shape(),
        [2, 2]
    );
}

#[test]
fn convolution_shapes_empty_batch_and_invalid_options() {
    let input = Tensor::zeros(&[0, 4, 5, 7]).unwrap();
    let weight = Tensor::zeros(&[6, 2, 2, 4]).unwrap();
    let options = ConvOptions {
        padding: ConvPadding::Same,
        groups: 2,
        ..Default::default()
    };

    assert_eq!(
        input.conv2d(&weight, None, options).unwrap().shape(),
        [0, 6, 5, 7]
    );

    for invalid in [
        ConvOptions {
            stride: [0, 1],
            ..options
        },
        ConvOptions {
            stride: [2, 1],
            ..options
        },
        ConvOptions {
            dilation: [1, 0],
            ..options
        },
        ConvOptions {
            groups: 0,
            ..options
        },
        ConvOptions {
            groups: 3,
            ..options
        },
    ] {
        assert!(input.conv2d(&weight, None, invalid).is_err());
    }

    assert!(
        Tensor::zeros(&[1, 4, 1, 2])
            .unwrap()
            .conv2d(
                &weight,
                None,
                ConvOptions {
                    groups: 2,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(
        input
            .conv2d(&weight, Some(&Tensor::zeros(&[]).unwrap()), options)
            .is_err()
    );
    assert!(
        Tensor::from_slice(&[1f64])
            .unwrap()
            .reshape(&[1, 1, 1])
            .unwrap()
            .conv1d(
                &Tensor::zeros(&[1, 1, 1]).unwrap(),
                None,
                Default::default()
            )
            .is_err()
    );
}

/// Separate output-driven f64 definition; adjoints accumulate edges of that
/// definition, independently of the production transposed-convolution packer.
fn oracle(
    (input, weight): (&[f32], &[f32]),
    seed: &[f32],
    options: ConvOptions<2>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let shape = [1, 4, 5, 7];
    let kernel = [6, 2, 2, 3];
    let groups = options.groups;
    let stride = options.stride;
    let dilation = options.dilation;

    let padding = match options.padding {
        ConvPadding::Zeros(padding) => padding,
        _ => unreachable!(),
    };

    let oh = (shape[2] + 2 * padding[0] - dilation[0] * (kernel[2] - 1) - 1) / stride[0] + 1;
    let ow = (shape[3] + 2 * padding[1] - dilation[1] * (kernel[3] - 1) - 1) / stride[1] + 1;

    let mut output = vec![0f64; kernel[0] * oh * ow];
    let mut dx = vec![0f64; input.len()];
    let mut dw = vec![0f64; weight.len()];

    for co in 0..kernel[0] {
        for y in 0..oh {
            for x in 0..ow {
                let out = (co * oh + y) * ow + x;
                for ci in 0..kernel[1] {
                    for kh in 0..kernel[2] {
                        for kw in 0..kernel[3] {
                            let iy =
                                (y * stride[0] + kh * dilation[0]) as isize - padding[0] as isize;
                            let ix =
                                (x * stride[1] + kw * dilation[1]) as isize - padding[1] as isize;

                            if !(0..shape[2] as isize).contains(&iy)
                                || !(0..shape[3] as isize).contains(&ix)
                            {
                                continue;
                            }

                            let channel = co / (kernel[0] / groups) * kernel[1] + ci;
                            let left = (channel * shape[2] + iy as usize) * shape[3] + ix as usize;
                            let right = ((co * kernel[1] + ci) * kernel[2] + kh) * kernel[3] + kw;

                            output[out] += f64::from(input[left]) * f64::from(weight[right]);
                            dx[left] += f64::from(seed[out]) * f64::from(weight[right]);
                            dw[right] += f64::from(seed[out]) * f64::from(input[left]);
                        }
                    }
                }
            }
        }
    }

    (output, dx, dw)
}

fn agrees(actual: &[f32], expected: &[f64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(&actual, &expected)| (f64::from(actual) - expected).abs() <= 1e-6)
}

#[test]
fn forward_and_seeded_gradients_match_independent_f64_definition() {
    for stride in [[1, 1], [2, 1], [1, 3]] {
        for dilation in [[1, 1], [2, 2]] {
            let options = ConvOptions {
                groups: 2,
                stride,
                dilation,
                padding: ConvPadding::Zeros([1, 2]),
            };

            let input = tensor(&[1, 4, 5, 7]);
            let weight = tensor(&[6, 2, 2, 3]);
            let output = input.conv2d(&weight, None, options).unwrap();
            let seed = values(output.numel());

            let (expected, dx, dw) = oracle(
                (
                    &input.to_vec::<f32>().unwrap(),
                    &weight.to_vec::<f32>().unwrap(),
                ),
                &seed,
                options,
            );

            assert!(agrees(&output.to_vec::<f32>().unwrap(), &expected));

            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(seed, output.shape()).unwrap()),
                    ..Default::default()
                })
                .unwrap();

            assert!(agrees(&input.grad().unwrap().to_vec::<f32>().unwrap(), &dx));
            assert!(agrees(
                &weight.grad().unwrap().to_vec::<f32>().unwrap(),
                &dw
            ));

            let mut fault = output.to_vec::<f32>().unwrap();
            fault[0] += 0.01;
            assert!(!agrees(&fault, &expected));
        }
    }
}

#[test]
fn packed_configurations_match_scalar_bits_at_panel_edges() {
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    for (rows, channels, kernel) in [
        (5, 15, 1),
        (6, 16, 3),
        (7, 17, 3),
        (129, 35, 3),
        (259, 33, 1),
    ] {
        let input = values(3 * (rows + kernel - 1));
        let weights = values(channels * 3 * kernel);

        let run = |mode: DispatchMode| {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(mode)
                .build()
                .unwrap();
            runtime.enter(|| {
                Tensor::from_iter(input.iter().copied(), &[1, 3, rows + kernel - 1])
                    .unwrap()
                    .conv1d(
                        &Tensor::from_iter(weights.iter().copied(), &[channels, 3, kernel])
                            .unwrap(),
                        None,
                        Default::default(),
                    )
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
            })
        };

        let expected = run(DispatchMode::force("conv1d_cpu_scalar", "1.0.0"));
        for workers in [1, 2, 4] {
            if workers > 1 && (!cfg!(feature = "parallel") || workers > team_limit()) {
                continue;
            }

            let config = match workers {
                1 => "conv-serial-avx2",
                2 => "conv-team2-avx2",
                _ => "conv-team4-avx2",
            };

            let actual = run(DispatchMode::force_schedule(
                ("conv1d_cpu_avx2", "1.0.0"),
                (config, workers),
            ));

            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn logical_layouts_strided_seeds_and_worker_budgets_preserve_all_gradient_bits() {
    let reverse = [
        crate::IndexSpec::Ellipsis,
        crate::IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        },
    ];

    let run = |layout: u8, workers: u32| {
        let runtime = Runtime::builder()
            .dispatch_mode(if crate::ops::shared::simd::Isa::Avx2.host_available() {
                let effective = if cfg!(feature = "parallel") {
                    workers
                } else {
                    1
                };
                DispatchMode::force_schedule(
                    ("conv2d_cpu_avx2", "1.0.0"),
                    (
                        match effective {
                            1 => "conv-serial-avx2",
                            2 => "conv-team2-avx2",
                            _ => "conv-team4-avx2",
                        },
                        effective,
                    ),
                )
            } else {
                DispatchMode::automatic()
            })
            .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let input = Tensor::from_iter(values(2 * 4 * 5 * 7), &[2, 4, 5, 7]).unwrap();
            let input = match layout {
                1 => input
                    .permute(&[0, 2, 3, 1])
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .permute(&[0, 3, 1, 2])
                    .unwrap(),
                2 => input
                    .index(&reverse)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .index(&reverse)
                    .unwrap(),
                _ => input,
            }
            .requires_grad(true)
            .unwrap();

            let weight = tensor(&[6, 2, 3, 3]);
            let bias = tensor(&[6]);

            let output = input
                .conv2d(
                    &weight,
                    Some(&bias),
                    ConvOptions {
                        groups: 2,
                        padding: ConvPadding::Zeros([1, 1]),
                        ..Default::default()
                    },
                )
                .unwrap();
            let seed = Tensor::from_iter(values(output.numel()), output.shape()).unwrap();
            let seed = if layout == 0 {
                seed
            } else {
                seed.permute(&[0, 2, 3, 1])
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .permute(&[0, 3, 1, 2])
                    .unwrap()
            };
            let forward = output.to_vec::<f32>().unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    ..Default::default()
                })
                .unwrap();

            [
                forward,
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                weight.grad().unwrap().to_vec::<f32>().unwrap(),
                bias.grad().unwrap().to_vec::<f32>().unwrap(),
            ]
            .map(|values| values.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        })
    };

    let baseline = run(0, 1);
    let limit = team_limit();
    for layout in 0..3 {
        for workers in [1, 2, 4].into_iter().filter(|&workers| workers <= limit) {
            assert_eq!(run(layout, workers), baseline);
        }
    }
}

#[test]
fn canonical_zero_nonfinite_and_failure_boundaries() {
    let runtime = Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::none())
        .cpu_execution(
            crate::runtime::CpuExecutionOptions::new()
                .with_threading(crate::runtime::CpuThreading::CallerOnly)
                .with_max_workers(4),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for (left, right) in [
            (f32::MIN_POSITIVE, -f32::MIN_POSITIVE),
            (f32::INFINITY, 1.),
            (f32::NAN, 1.),
            (-0., 1.),
        ] {
            let input = Tensor::from_iter([left], &[1, 1, 1]).unwrap();
            let weight = Tensor::from_iter([right], &[1, 1, 1]).unwrap();

            let actual = input
                .conv1d(&weight, None, Default::default())
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0];
            let expected = left.mul_add(right, 0.);

            assert!(
                actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan())
            );
        }
    });
}
