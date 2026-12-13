//! Backward leaves must obey runtime masks even when forward dispatch is automatic.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BackwardOptions, Bf16, BuiltinCpuProvider, Dtype, F16, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, ReduceOptions, Runtime, SliceRange, Tensor,
};

fn feature_runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut masks = vec![CpuFeatures::none()];

    if host.sse2() {
        masks.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        masks.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    masks
        .into_iter()
        .flat_map(|features| {
            [1, 2, 4].map(|workers| {
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(features)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap()
            })
        })
        .collect()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    match tensor.dtype().name() {
        "f64" => tensor
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect(),
        "f16" => tensor
            .to_vec::<F16>()
            .unwrap()
            .into_iter()
            .map(|value| u64::from(value.to_bits()))
            .collect(),
        "bf16" => tensor
            .to_vec::<Bf16>()
            .unwrap()
            .into_iter()
            .map(|value| u64::from(value.to_bits()))
            .collect(),
        _ => tensor
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|value| u64::from(value.to_bits()))
            .collect(),
    }
}

fn offset_matrix(extent: usize, dtype: &Dtype, values: impl Iterator<Item = f32>) -> Tensor {
    Tensor::from_iter(values.take(19 * (extent + 2)), &[19, extent + 2])
        .unwrap()
        .cast(dtype)
        .unwrap()
        .slice(0, SliceRange::new(1, 18))
        .unwrap()
        .slice(1, SliceRange::new(1, extent + 1))
        .unwrap()
}

fn backward(input: &Tensor, output: &Tensor, seed: Tensor) -> Vec<u64> {
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.shape(), input.shape());
    assert_eq!(gradient.dtype(), input.dtype());
    bits(&gradient)
}

#[test]
fn extrema_scatter_vjps_match_bits_under_runtime_masks_with_offsets_and_tails() {
    let runtimes = feature_runtimes();

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for extent in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            for transposed in [false, true] {
                for minimum in [false, true] {
                    let mut expected = None;

                    for runtime in &runtimes {
                        let actual = runtime.enter(|| {
                            let input = offset_matrix(
                                extent,
                                dtype,
                                (0..).map(|index| (index % 5) as f32 - 2.0),
                            );

                            let input = if transposed {
                                input.transpose(0, 1).unwrap()
                            } else {
                                input
                            };
                            let input = input.requires_grad(true).unwrap();

                            let axis = if transposed { 0 } else { 1 };
                            let options = ReduceOptions::new(vec![axis], false);

                            let output = if minimum {
                                input.min_dims(&options).unwrap()
                            } else {
                                input.max_dims(&options).unwrap()
                            };

                            let seed = Tensor::from_iter(
                                (0..17).map(|index| (index % 7) as f32 * 0.25 - 0.75),
                                &[17],
                            )
                            .unwrap()
                            .cast(dtype)
                            .unwrap();

                            backward(&input, &output, seed)
                        });

                        assert!(actual.iter().any(|bits| *bits != 0));

                        if let Some(expected) = &expected {
                            assert_eq!(
                                &actual,
                                expected,
                                "{} extent={extent}, transposed={transposed}, min={minimum}",
                                dtype.name()
                            );
                        } else {
                            expected = Some(actual);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn scan_reverse_vjps_match_bits_under_runtime_masks_with_offsets_and_tails() {
    let runtimes = feature_runtimes();

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for extent in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            for transposed in [false, true] {
                for zeros in [false, true] {
                    for product in [false, true] {
                        let mut expected = None;

                        for runtime in &runtimes {
                            let actual = runtime.enter(|| {
                                let values = (0..).map(|index| {
                                    if zeros && index % 11 == 0 {
                                        0.0
                                    } else {
                                        [1.0, -1.0, 0.5, 2.0][index % 4]
                                    }
                                });

                                let input = offset_matrix(extent, dtype, values);
                                let seed = offset_matrix(
                                    extent,
                                    dtype,
                                    (0..).map(|index| (index % 7) as f32 * 0.25 - 0.75),
                                );

                                let (input, seed) = if transposed {
                                    (
                                        input.transpose(0, 1).unwrap(),
                                        seed.transpose(0, 1).unwrap(),
                                    )
                                } else {
                                    (input, seed)
                                };

                                let input = input.requires_grad(true).unwrap();
                                let axis = if transposed { 0 } else { 1 };
                                let output = if product {
                                    input.cumprod(axis).unwrap()
                                } else {
                                    input.cumsum(axis).unwrap()
                                };

                                backward(&input, &output, seed)
                            });

                            if let Some(expected) = &expected {
                                assert_eq!(
                                    &actual,
                                    expected,
                                    "{} extent={extent}, transposed={transposed}, zeros={zeros}, product={product}",
                                    dtype.name()
                                );
                            } else {
                                expected = Some(actual);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sigmoid_and_silu_vjps_match_bits_under_runtime_masks_with_offsets_and_tails() {
    let runtimes = feature_runtimes();

    for extent in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 4099] {
        for transposed in [false, true] {
            for silu in [false, true] {
                let mut expected = None;
                for runtime in &runtimes {
                    let actual = runtime.enter(|| {
                        let values = (0..).map(|index| {
                            [
                                -104.0, -100.0, -30.0, -20.0, -2.0, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0,
                                10.0, 20.0, 30.0, 100.0,
                            ][index % 15]
                        });

                        let input = offset_matrix(extent, &F32_DTYPE, values);
                        let seed = offset_matrix(
                            extent,
                            &F32_DTYPE,
                            (0..).map(|index| (index % 7) as f32 * 0.25 - 0.75),
                        );

                        let (input, seed) = if transposed {
                            (
                                input.transpose(0, 1).unwrap(),
                                seed.transpose(0, 1).unwrap(),
                            )
                        } else {
                            (input, seed)
                        };

                        let input = input.requires_grad(true).unwrap();
                        let output = if silu {
                            input.silu().unwrap()
                        } else {
                            input.sigmoid().unwrap()
                        };

                        backward(&input, &output, seed)
                    });

                    assert!(actual.iter().any(|bits| *bits != 0));

                    if let Some(expected) = &expected {
                        assert_eq!(
                            &actual, expected,
                            "extent={extent}, transposed={transposed}, silu={silu}"
                        );
                    } else {
                        expected = Some(actual);
                    }
                }
            }
        }
    }
}

#[test]
fn sigmoid_and_silu_packed_vjps_execute_masked_teams_and_preserve_bits() {
    for family in ["sigmoid", "silu"] {
        let mut expected = None;

        for (index, masked) in feature_runtimes().into_iter().enumerate() {
            let workers = [1, 2, 4][index % 3];

            if workers > 1 && !cfg!(feature = "parallel") {
                continue;
            }
            // A three-core host (a macOS ARM64 runner) grants no team of four.
            if workers as usize
                > masked
                    .cpu_executor()
                    .client_worker_limit(masked.cpu_client())
            {
                continue;
            }

            let schedule = match workers {
                1 => "serial-scalar-cleanup",
                2 => "team2-scalar-cleanup",
                _ => "team4-scalar-cleanup",
            };

            let runtime = Runtime::builder()
                .fusion(false)
                .cpu_features(masked.cpu_features())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_mode(DispatchMode::force_schedule(
                    (format!("{family}_cpu_scalar"), "1.0.0"),
                    (schedule, workers),
                ))
                .dispatch_trace_limit(32)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let length = 65_539;
                let input = Tensor::from_iter(
                    (0..length + 2).map(|index| (index % 29) as f32 * 0.25 - 3.5),
                    &[length + 2],
                )
                .unwrap()
                .slice(0, SliceRange::new(1, length + 1))
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let seed = Tensor::from_iter(
                    (0..length + 2).map(|index| (index % 11) as f32 * 0.125 - 0.75),
                    &[length + 2],
                )
                .unwrap()
                .slice(0, SliceRange::new(1, length + 1))
                .unwrap();

                let output = if family == "silu" {
                    input.silu().unwrap()
                } else {
                    input.sigmoid().unwrap()
                };

                backward(&input, &output, seed)
            });

            assert!(
                runtime.selected_paths().iter().any(|path| {
                    path.name == "adjoint_pointwise_cpu" && path.workers() == workers
                })
            );

            if let Some(expected) = &expected {
                assert_eq!(&actual, expected, "{family}, workers={workers}");
            } else {
                expected = Some(actual);
            }
        }
    }
}
