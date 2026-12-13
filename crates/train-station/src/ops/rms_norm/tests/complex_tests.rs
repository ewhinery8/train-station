use crate::dtype::Complex;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{BackwardOptions, C64, C128, Tensor};

fn loss<C: Complex>(values: &[C], weight: &[C], seed: &[C]) -> f64 {
    let input = Tensor::from_iter(values.iter().copied(), &[1, 3]).unwrap();
    let weight = Tensor::from_slice(weight).unwrap();

    input
        .rms_norm_eps(&[3], Some(&weight), 0.125)
        .unwrap()
        .to_vec::<C>()
        .unwrap()
        .iter()
        .zip(seed)
        .map(|(value, seed)| {
            let (real, imaginary) = value.parts();
            let (seed_real, seed_imaginary) = seed.parts();
            real * seed_real + imaginary * seed_imaginary
        })
        .sum()
}

fn gradients<C: Complex>() {
    let values = [
        C::from_parts(0.5, 0.25),
        C::from_parts(1.0, -0.125),
        C::from_parts(0.75, 0.5),
    ];
    let weights = [
        C::from_parts(0.25, -0.5),
        C::from_parts(0.75, 0.125),
        C::from_parts(-0.5, 0.25),
    ];
    let seed = [
        C::from_parts(-0.5, 0.25),
        C::from_parts(0.125, 0.5),
        C::from_parts(0.75, -0.25),
    ];

    for tracking in [1, 2, 3] {
        let input = Tensor::from_iter(values, &[1, 3])
            .unwrap()
            .requires_grad(tracking & 1 != 0)
            .unwrap();
        let weight = Tensor::from_slice(&weights)
            .unwrap()
            .requires_grad(tracking & 2 != 0)
            .unwrap();
        let output = input.rms_norm_eps(&[3], Some(&weight), 0.125).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter(seed, &[1, 3]).unwrap()),
                ..Default::default()
            })
            .unwrap();

        let step = if size_of::<C>() == 8 { 0.002 } else { 0.000001 };
        for (bit, primal) in [(1, &input), (2, &weight)] {
            if tracking & bit == 0 {
                assert!(primal.grad().is_none());
                continue;
            }
            let gradient = primal.grad().unwrap().to_vec::<C>().unwrap();
            for index in 0..3 {
                for component in 0..2 {
                    let mut plus = if bit == 1 { values } else { weights };
                    let mut minus = plus;
                    let (real, imaginary) = plus[index].parts();

                    plus[index] = C::from_parts(
                        real + if component == 0 { step } else { 0.0 },
                        imaginary + if component == 1 { step } else { 0.0 },
                    );
                    minus[index] = C::from_parts(
                        real - if component == 0 { step } else { 0.0 },
                        imaginary - if component == 1 { step } else { 0.0 },
                    );

                    let expected = if bit == 1 {
                        (loss(&plus, &weights, &seed) - loss(&minus, &weights, &seed))
                            / (2.0 * step)
                    } else {
                        (loss(&values, &plus, &seed) - loss(&values, &minus, &seed)) / (2.0 * step)
                    };

                    let parts = gradient[index].parts();
                    let actual = if component == 0 { parts.0 } else { parts.1 };

                    assert!(
                        (actual - expected).abs()
                            < if size_of::<C>() == 8 {
                                0.0002
                            } else {
                                0.00000001
                            },
                        "{actual} != {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn c64_nonuniform_seed_and_requested_weights_match_real_coordinate_differences() {
    gradients::<C64>();
}
#[test]
fn c128_nonuniform_seed_and_requested_weights_match_real_coordinate_differences() {
    gradients::<C128>();
}

#[test]
fn complex_rms_uses_square_instead_of_squared_magnitude_and_handles_empty_rows() {
    let input = Tensor::from_iter([C128::new(0.0, 2.0)], &[1, 1]).unwrap();
    let output = input
        .rms_norm_eps(&[1], None, 0.0)
        .unwrap()
        .to_vec::<C128>()
        .unwrap();

    assert_eq!(output, [C128::new(1.0, 0.0)]);

    let empty = Tensor::from_iter(std::iter::empty::<C64>(), &[0, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_iter([C64::new(1.0, 0.0); 3], &[3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = empty.rms_norm(&[3], Some(&weight)).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_iter(std::iter::empty::<C64>(), &[0, 3]).unwrap()),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(
        weight.grad().unwrap().to_vec::<C64>().unwrap(),
        [C64::new(0.0, 0.0); 3]
    );
    assert_eq!(empty.grad().unwrap().numel(), 0);
}

#[test]
fn complex_weight_only_retained_backward_reuses_native_saves() {
    let input = Tensor::from_iter([C128::new(1.0, 0.25), C128::new(0.5, -0.125)], &[1, 2]).unwrap();
    let weight = Tensor::from_iter([C128::new(0.75, 0.25); 2], &[2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_iter([C128::new(0.5, -0.25), C128::new(-0.25, 0.75)], &[1, 2]).unwrap();

    let output = input.rms_norm(&[2], Some(&weight)).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    let first = weight.grad().unwrap().to_vec::<C128>().unwrap();
    weight.zero_grad().unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(weight.grad().unwrap().to_vec::<C128>().unwrap(), first);
    assert!(input.grad().is_none());
}

fn configured<C: Complex>(workers: u32) -> Vec<(u64, u64)> {
    let schedule = if workers == 1 {
        "rms-complex-serial"
    } else {
        "rms-complex-team4"
    };

    let runtime = crate::Runtime::builder()
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            ("rms_norm_complex_cpu_scalar", "1.0.0"),
            (schedule, workers),
        ))
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::from_iter(
            (0..17425).map(|index| {
                C::from_parts(0.5 + (index % 7) as f64 / 16.0, (index % 5) as f64 / 32.0)
            }),
            &[1025, 17],
        )
        .unwrap()
        .index(&[
            crate::IndexSpec::Ellipsis,
            crate::IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            },
        ])
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let weight = Tensor::from_iter(
            (0..17).map(|index| C::from_parts(0.5, index as f64 / 64.0)),
            &[17],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();

        let output = input.rms_norm(&[17], Some(&weight)).unwrap();
        let seed = Tensor::from_iter(
            (0..17425).map(|index| C::from_parts((index % 11) as f64 / 16.0, -0.25)),
            output.shape(),
        )
        .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..Default::default()
            })
            .unwrap();

        [output, input.grad().unwrap(), weight.grad().unwrap()]
            .iter()
            .flat_map(|tensor| tensor.to_vec::<C>().unwrap())
            .map(|value| {
                let (real, imaginary) = value.parts();
                (real.to_bits(), imaginary.to_bits())
            })
            .collect()
    })
}

#[test]
fn complex_row_schedules_preserve_forward_and_all_vjp_bits() {
    // The only row team has four workers, which a host with fewer cores does not grant.
    if cfg!(feature = "parallel") && team_limit() >= 4 {
        assert_eq!(configured::<C64>(1), configured::<C64>(4));
        assert_eq!(configured::<C128>(1), configured::<C128>(4));
    } else {
        assert!(!configured::<C64>(1).is_empty());
        assert!(!configured::<C128>(1).is_empty());
    }
}

#[test]
fn complex_affine_dtype_and_shape_fail_at_inference() {
    let input = Tensor::from_iter([C64::new(1.0, 0.25); 3], &[1, 3]).unwrap();
    let wide = Tensor::from_slice(&[C128::new(1.0, 0.0); 3]).unwrap();

    assert_eq!(
        input
            .rms_norm(&[3], Some(&wide))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        crate::ErrorKind::Dtype
    );
    assert_eq!(
        input.rms_norm(&[2], None).map(|_| ()).unwrap_err().kind(),
        crate::ErrorKind::Shape
    );
}

fn vector_configurations<C: Complex>() {
    use crate::ops::{
        rms_norm::RmsNorm,
        shared::normalization::{Normalization, NormalizationKind},
    };
    use crate::runtime::CpuFeatures;
    use crate::{BuiltinCpuProvider, Runtime};

    for features in [
        CpuFeatures::NONE,
        CpuFeatures::NONE.with_sse2(true),
        CpuFeatures::ALL.with_fma(false),
        CpuFeatures::ALL,
    ] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for extent in [0, 1, 17, 65, 513, 1025] {
                let source = Tensor::from_iter(
                    (0..4 * extent).map(|index| {
                        C::from_parts(
                            0.5 + (index % 17) as f64 / 32.0,
                            (index % 11) as f64 / 64.0 - 0.125,
                        )
                    }),
                    &[4, extent],
                )
                .unwrap();
                let weight = Tensor::from_iter(
                    (0..extent).map(|index| C::from_parts(0.75, (index % 5) as f64 / 32.0)),
                    &[extent],
                )
                .unwrap();
                let strided = source
                    .transpose(0, 1)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap();

                for source in [source, strided] {
                    let operation = RmsNorm(
                        Normalization::new(NormalizationKind::Rms, &[extent], (true, false, 0.125))
                            .unwrap(),
                    );

                    assert!(
                        crate::kernel::verify_multi_output(
                            &runtime,
                            &operation,
                            &[source, weight.clone()]
                        ) > 0
                    );
                }
            }
        });
    }
}

#[test]
fn complex_vector_forward_preserves_scalar_values_and_statistics_with_feature_masks() {
    vector_configurations::<C64>();
    vector_configurations::<C128>();
}

fn forced_vector<C: Complex>(
    kernel: &str,
    workers: u32,
) -> Result<Vec<(u64, u64)>, crate::TensorError> {
    let schedule = match workers {
        1 => "rms-complex-serial",
        2 => "rms-complex-team2",
        _ => "rms-complex-team4",
    };

    let runtime = crate::Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, workers),
        ))
        .dispatch_trace_limit(32)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let source = Tensor::from_iter(
            (0..260).map(|index| {
                C::from_parts(0.5 + (index % 17) as f64 / 32.0, (index % 11) as f64 / 64.0)
            }),
            &[4, 65],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let weight = Tensor::from_iter(
            (0..65).map(|index| C::from_parts(0.75, (index % 5) as f64 / 32.0)),
            &[65],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();

        let output = source.rms_norm_eps(&[65], Some(&weight), 0.125).unwrap();
        let seed = Tensor::from_iter(
            (0..260).map(|index| C::from_parts((index % 7) as f64 / 32.0 - 0.25, 0.125)),
            &[4, 65],
        )
        .unwrap();

        if let Err(error) = output.backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        }) {
            assert!(source.grad().is_none());
            assert!(weight.grad().is_none());
            assert!(runtime.selected_paths().is_empty());
            return Err(error);
        }

        let paths = runtime.selected_paths();
        let path = paths
            .iter()
            .find(|path| path.name == kernel)
            .expect("forced complex RMS path was executed");
        assert_eq!(path.configuration().name(), schedule);
        assert_eq!(path.workers(), workers);
        assert_eq!(
            path.isa() == crate::kernel::IsaLane::Scalar,
            kernel.ends_with("scalar")
        );

        Ok([output, source.grad().unwrap(), weight.grad().unwrap()]
            .iter()
            .flat_map(|tensor| tensor.to_vec::<C>().unwrap())
            .map(|value| {
                let (real, imaginary) = value.parts();
                (real.to_bits(), imaginary.to_bits())
            })
            .collect())
    })
}

fn forced_vector_parity<C: Complex>() {
    use crate::ops::shared::simd::Isa;

    let scalar = forced_vector::<C>("rms_norm_complex_cpu_scalar", 1).unwrap();
    for (isa, name) in [
        (Isa::Sse, "rms_norm_complex_cpu_sse"),
        (Isa::Avx2, "rms_norm_complex_cpu_avx2"),
        (Isa::Avx512, "rms_norm_complex_cpu_avx512"),
    ] {
        if isa.host_available() {
            for workers in [1, 2, 4]
                .into_iter()
                .filter(|&workers| workers <= team_limit())
            {
                let result = forced_vector::<C>(name, workers);
                if workers == 1 || cfg!(feature = "parallel") {
                    assert_eq!(scalar, result.unwrap());
                } else {
                    let error = result.unwrap_err();
                    assert_eq!(error.kind(), crate::ErrorKind::Catalog);
                    assert!(
                        error
                            .message()
                            .contains("forced configuration is ineligible")
                    );
                }
            }
        }
    }
}

#[test]
fn forced_complex_vector_normalization_preserves_seeded_input_and_weight_vjp_bits() {
    forced_vector_parity::<C64>();
    forced_vector_parity::<C128>();
}
