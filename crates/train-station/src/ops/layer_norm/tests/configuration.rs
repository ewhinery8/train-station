use crate::dtype::{Bf16, F16};
use crate::ops::layer_norm::LayerNorm;
use crate::ops::layer_norm::storage::{Float, Storage};
use crate::ops::rms_norm::RmsNorm;
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::{
    BackwardOptions, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, Runtime, SliceRange,
    Tensor,
};

fn input<E: Storage>(extent: usize, strided: bool) -> Tensor {
    let shape = if strided {
        [extent + 1, 4]
    } else {
        [4, extent + 1]
    };

    let tensor = Tensor::from_iter(
        (0..4 * (extent + 1))
            .map(|index| E::compress(E::Float::from_f64((index % 19) as f64 * 0.125 - 0.75))),
        &shape,
    )
    .unwrap();

    if strided {
        tensor
            .slice(0, SliceRange::new(1, extent + 1))
            .unwrap()
            .transpose(0, 1)
            .unwrap()
    } else {
        tensor.slice(1, SliceRange::new(1, extent + 1)).unwrap()
    }
}

fn bits<E: Storage>(tensor: &Tensor) -> Vec<u64> {
    tensor
        .to_vec::<E>()
        .unwrap()
        .into_iter()
        .map(|value| value.expand().to_f64().to_bits())
        .collect()
}

fn invariance<E: Storage>() {
    for extent in [0, 1, 7, 33, 513, 1025] {
        for strided in [false, true] {
            for rms in [false, true] {
                let mut expected = None;

                for (features, workers) in [
                    (CpuFeatures::NONE, 1),
                    (CpuFeatures::NONE.with_sse2(true), 4),
                    (CpuFeatures::ALL, 4),
                ] {
                    let runtime = Runtime::builder()
                        .fusion(false)
                        .cpu_features(features)
                        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                        .install(BuiltinCpuProvider)
                        .unwrap()
                        .build()
                        .unwrap();

                    let observed = runtime.enter(|| {
                        let source = input::<E>(extent, strided).requires_grad(true).unwrap();
                        let output = if rms {
                            source.rms_norm_eps(&[extent], None, 0.125).unwrap()
                        } else {
                            source.layer_norm_eps(&[extent], None, None, 0.125).unwrap()
                        };
                        let values = bits::<E>(&output);
                        let seed = input::<E>(extent, !strided);

                        output
                            .backward_with(BackwardOptions {
                                seed: Some(seed),
                                retain: false,
                            })
                            .unwrap();

                        (values, bits::<E>(&source.grad().unwrap()))
                    });

                    if let Some(expected) = &expected {
                        assert_eq!(&observed, expected);
                    } else {
                        expected = Some(observed);
                    }
                }
            }
        }
    }
}

#[test]
fn typed_rows_and_vjps_are_bitwise_invariant_across_cpu_caps_workers_offsets_and_tails() {
    invariance::<f64>();
    invariance::<F16>();
    invariance::<Bf16>();
}

fn configurations<E: Storage, A: Storage>() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for extent in [0, 1, 7, 513, 1025] {
            let source = input::<E>(extent, true);

            let weight = Tensor::from_iter(
                (0..extent).map(|index| A::compress(A::Float::from_f64(0.25 + (index % 3) as f64))),
                &[extent],
            )
            .unwrap();
            let bias = Tensor::from_iter(
                (0..extent).map(|index| A::compress(A::Float::from_f64((index % 5) as f64 - 2.0))),
                &[extent],
            )
            .unwrap();

            let layer = LayerNorm(
                Normalization::new(NormalizationKind::Layer, &[extent], (true, true, 0.125))
                    .unwrap(),
            );
            let rms = RmsNorm(
                Normalization::new(NormalizationKind::Rms, &[extent], (true, false, 0.125))
                    .unwrap(),
            );

            for source in [source.clone(), source.contiguous().unwrap()] {
                assert!(
                    crate::kernel::verify_multi_output(
                        &runtime,
                        &layer,
                        &[source.clone(), weight.clone(), bias.clone()]
                    ) > 0
                );
                assert!(
                    crate::kernel::verify_multi_output(&runtime, &rms, &[source, weight.clone()])
                        > 0
                );
            }
        }
    });
}

#[test]
fn every_typed_forward_configuration_preserves_value_and_statistics_bytes() {
    configurations::<f64, f64>();
    configurations::<F16, F16>();
    configurations::<F16, f32>();
    configurations::<Bf16, Bf16>();
    configurations::<Bf16, f32>();
}

#[test]
fn typed_vector_forward_configurations_obey_masks_and_remain_force_only() {
    use crate::Numerics;
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::{Operation, TensorSpec};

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
            let source = input::<f64>(65, true);
            let operation = LayerNorm(
                Normalization::new(NormalizationKind::Layer, &[65], (false, false, 0.125)).unwrap(),
            );

            let inputs = [TensorSpec::new(
                source.dtype().identity(),
                source.layout(),
                source.device().identity(),
            )];
            let inferred = LayerNorm::infer(operation.attributes(), &inputs)
                .unwrap()
                .into_consist();
            let outputs: Vec<_> = inferred
                .as_ref()
                .iter()
                .map(TensorSpec::as_borrowed)
                .collect();

            let signature = KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: Numerics::STRICT,
            };

            for kernel in runtime
                .catalog()
                .kernels()
                .iter()
                .filter(|kernel| kernel.identity().name.starts_with("layer_norm_cpu_typed_"))
            {
                let enabled = kernel.features_enabled(runtime.catalog().disabled_kernel_features());

                if features == CpuFeatures::NONE
                    || (kernel.identity().name.ends_with("avx2") && !features.fma())
                {
                    assert!(!enabled);
                }

                if enabled && kernel.supports(operation.attributes(), signature) {
                    let configurations = kernel.configurations(
                        operation.attributes(),
                        ConfigurationQuery::new(signature, None, 1),
                    );
                    assert!(!configurations.is_empty());
                    for configuration in configurations.as_slice() {
                        assert!(configuration.force_only());
                        assert_ne!(configuration.isa(), IsaLane::Scalar);
                    }
                }
            }

            assert!(crate::kernel::verify_multi_output(&runtime, &operation, &[source]) > 0);
        });
    }
}

fn forced<E: Storage>(mode: crate::DispatchMode, rms: bool) -> (Vec<u64>, Vec<u64>) {
    let expected_kernel = mode.forced_name().unwrap().to_owned();
    let expected_schedule = mode.forced_configuration().map(str::to_owned);

    let runtime = Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_mode(mode)
        .dispatch_trace_limit(32)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let source = input::<E>(65, true).requires_grad(true).unwrap();
        let output = if rms {
            source.rms_norm_eps(&[65], None, 0.125).unwrap()
        } else {
            source.layer_norm_eps(&[65], None, None, 0.125).unwrap()
        };
        let values = bits::<E>(&output);

        let paths = runtime.selected_paths();
        let path = paths
            .iter()
            .find(|path| path.name == expected_kernel)
            .expect("forced normalization path was executed");

        if let Some(schedule) = expected_schedule.as_deref() {
            assert_eq!(path.configuration().name(), schedule);
            assert_ne!(path.isa(), crate::kernel::IsaLane::Scalar);
        }

        output
            .backward_with(BackwardOptions {
                seed: Some(input::<E>(65, false)),
                retain: false,
            })
            .unwrap();

        (values, bits::<E>(&source.grad().unwrap()))
    })
}

fn forced_parity<E: Storage>() {
    use crate::DispatchMode;
    use crate::ops::shared::simd::Isa;

    for rms in [false, true] {
        let prefix = if rms { "rms_norm" } else { "layer_norm" };
        let scalar = forced::<E>(
            DispatchMode::force(format!("{prefix}_cpu_typed"), "1.0.0"),
            rms,
        );

        for (isa, suffix) in [
            (Isa::Sse, "sse"),
            (Isa::Avx2, "avx2"),
            (Isa::Avx512, "avx512"),
        ] {
            if isa.host_available() {
                let mode = DispatchMode::force_schedule(
                    (format!("{prefix}_cpu_typed_{suffix}"), "1.0.0"),
                    ("typed-vector-serial", 1),
                );
                assert_eq!(scalar, forced::<E>(mode, rms));
            }
        }
    }
}

#[test]
fn forced_typed_vector_normalization_preserves_seeded_vjp_bits() {
    forced_parity::<f64>();
    forced_parity::<F16>();
    forced_parity::<Bf16>();
}
