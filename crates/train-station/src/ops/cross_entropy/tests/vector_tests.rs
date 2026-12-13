//! Exact loss and saved-statistics bytes against the incumbent scalar kernel.

use crate::dtype::{Bf16, F16};
use crate::kernel::DispatchMode;
use crate::ops::{
    cross_entropy::kernels::typed_float::{Float, Storage},
    cross_entropy::{CrossEntropy, CrossEntropyOptions, LossReduction},
    shared::simd::Isa,
};
use crate::runtime::CpuFeatures;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, SliceRange, Tensor};

fn encode<S: Storage>(value: f64) -> S {
    S::narrow(S::Float::from_f64(value))
}

fn check<S: Storage>(runtime: &Runtime, classes: usize, special: bool) {
    runtime.enter(|| {
        let input = Tensor::from_iter(
            (0..4 * (classes + 1)).map(|index| {
                let value = if special {
                    [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN][index % 5]
                } else {
                    ((index * 7919 % 65521) as f64 - 32760.0) / 4096.0
                };
                encode::<S>(value)
            }),
            &[4, classes + 1],
        )
        .unwrap()
        .slice(1, SliceRange::new(1, classes + 1))
        .unwrap();
        let weight = Tensor::from_iter(
            (0..classes).map(|index| encode::<S>((index % 7) as f64 * 0.125)),
            &[classes],
        )
        .unwrap();
        let index = if classes == 0 {
            -100
        } else {
            classes as i64 - 1
        };
        let indices = Tensor::from_slice(&[index, -100, index, index]).unwrap();
        let byte = if classes == 0 { 255 } else { 0 };
        let bytes = Tensor::from_slice(&[byte, 255u8, byte, byte]).unwrap();
        let probabilities = Tensor::from_iter(
            (0..4 * classes).map(|index| encode::<S>((index % 5) as f64 * 0.0625)),
            &[4, classes],
        )
        .unwrap();
        let packed = input.contiguous().unwrap();
        let strided = packed
            .transpose(0, 1)
            .unwrap()
            .contiguous()
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        for input in [input, strided] {
            for (target, weighted, ignore) in [
                (&indices, false, -100),
                (&indices, true, -100),
                (&bytes, false, 255),
                (&probabilities, true, -100),
                (&probabilities, false, -100),
            ] {
                for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
                    for smoothing in [0.0, 0.125] {
                        let operation = CrossEntropy(
                            CrossEntropyOptions::new()
                                .with_reduction(reduction)
                                .with_ignore_index(ignore)
                                .with_label_smoothing(smoothing),
                        );
                        let mut inputs = vec![input.clone(), target.clone()];
                        if weighted {
                            inputs.push(weight.clone());
                        }
                        assert!(
                            crate::kernel::verify_multi_output(runtime, &operation, &inputs) > 0
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn typed_vector_losses_preserve_scalar_bytes_for_targets_weights_stages_and_tails() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    for classes in [0, 1, 17, 65, 513, 1025] {
        check::<f32>(&runtime, classes, false);
        check::<f64>(&runtime, classes, false);
        check::<F16>(&runtime, classes, false);
        check::<Bf16>(&runtime, classes, false);
    }
    check::<f64>(&runtime, 65, true);
    check::<F16>(&runtime, 65, true);
    check::<Bf16>(&runtime, 65, true);
}

#[test]
fn typed_vector_losses_respect_masked_feature_runtimes() {
    for features in [
        CpuFeatures::NONE,
        CpuFeatures::NONE.with_sse2(true),
        CpuFeatures::NONE.with_avx2(true),
        CpuFeatures::ALL.with_fma(false),
    ] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        for kernel in runtime.catalog().kernels() {
            if kernel.identity().name == "cross_entropy_cpu_avx2" && !features.fma() {
                assert!(!kernel.features_enabled(runtime.catalog().disabled_kernel_features()));
            }
        }
        check::<f64>(&runtime, 65, false);
        check::<F16>(&runtime, 65, false);
        check::<Bf16>(&runtime, 65, false);
    }
}

fn forced<S: Storage>(mode: DispatchMode) -> Vec<u64> {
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
        let source = Tensor::from_iter(
            (0..260).map(|index| encode::<S>((index % 23) as f64 / 16.0 - 0.75)),
            &[4, 65],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let target = Tensor::from_slice(&[0u8, 64, 255, 7]).unwrap();
        let output = source
            .cross_entropy_with(
                &target,
                CrossEntropyOptions::new()
                    .with_ignore_index(255)
                    .with_label_smoothing(0.125),
            )
            .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([encode::<S>(-0.75)], &[]).unwrap()),
                retain: false,
            })
            .unwrap();
        let paths = runtime.selected_paths();
        let path = paths
            .iter()
            .find(|path| path.name == expected_kernel)
            .expect("forced cross-entropy path was executed");
        if let Some(schedule) = expected_schedule.as_deref() {
            assert_eq!(path.configuration().name(), schedule);
            assert_ne!(path.isa(), crate::kernel::IsaLane::Scalar);
        }
        [output, source.grad().unwrap()]
            .iter()
            .flat_map(|tensor| tensor.to_vec::<S>().unwrap())
            .map(|value| value.widen().to_f64().to_bits())
            .collect()
    })
}

fn forced_parity<S: Storage>() {
    let scalar = forced::<S>(DispatchMode::force("cross_entropy_cpu_scalar", "1.0.0"));
    for (isa, name) in [
        (Isa::Sse, "cross_entropy_cpu_sse"),
        (Isa::Avx2, "cross_entropy_cpu_avx2"),
        (Isa::Avx512, "cross_entropy_cpu_avx512"),
    ] {
        if isa.host_available() {
            assert_eq!(
                scalar,
                forced::<S>(DispatchMode::force_schedule(
                    (name, "1.0.0"),
                    ("typed-vector-serial", 1)
                ))
            );
        }
    }
}

#[test]
fn forced_typed_vector_losses_preserve_seeded_vjp_bits() {
    forced_parity::<f32>();
    forced_parity::<f64>();
    forced_parity::<F16>();
    forced_parity::<Bf16>();
}
