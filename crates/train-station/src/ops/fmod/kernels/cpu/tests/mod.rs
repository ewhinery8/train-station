use crate::DispatchMode;
use crate::kernel::{FallbackReason, IsaLane, TailStrategy};
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

#[test]
#[cfg(feature = "parallel")]
fn scalar_fmod_runs_the_bound_team() {
    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let left: Vec<f32> = (0..width).map(|index| (index % 5) as f32 - 2.0).collect();
    let right = vec![2.0f32; width];
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("fmod_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let dividend = Tensor::from_slice(&left).unwrap();
        let divisor = Tensor::from_slice(&right).unwrap();
        let out = dividend.fmod(&divisor).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out[0].to_bits(), (left[0] % 2.0).to_bits());
        assert_eq!(out[width - 1].to_bits(), (left[width - 1] % 2.0).to_bits());
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, "fmod_cpu_scalar");
    assert_eq!(path.configuration().name(), "team2-scalar-cleanup");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.tail(), TailStrategy::ScalarCleanup);
    assert_eq!(path.tile_n(), 1);
    assert_eq!(path.fallback(), FallbackReason::Force);
}

#[test]
#[cfg(feature = "parallel")]
fn parallel_late_zero_divisor_is_nan_and_the_rest_is_intact() {
    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let left: Vec<f32> = (0..width).map(|index| (index % 5) as f32 - 2.0).collect();
    let mut right = vec![2.0f32; width];
    right[width - 1] = -0.0;
    right[width / 2 + 3] = 0.0;
    let runtime = Runtime::builder()
        .dispatch_mode(DispatchMode::force_schedule(
            ("fmod_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let out = Tensor::from_slice(&left)
            .unwrap()
            .fmod(&Tensor::from_slice(&right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        for (index, (value, divisor)) in out.iter().zip(&right).enumerate() {
            if *divisor == 0.0 {
                assert!(value.is_nan(), "index {index}");
            } else {
                assert_eq!(value.to_bits(), (left[index] % divisor).to_bits());
            }
        }
    });
}

#[test]
#[cfg(feature = "parallel")]
fn available_fmod_isa_paths_declare_native_scalar_lanes() {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return;
    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let left: Vec<f32> = (0..width).map(|index| (index % 5) as f32 - 2.0).collect();
    let right = vec![2.0f32; width];

    for (isa, kernel) in [
        (crate::ops::shared::simd::Isa::Avx2, "fmod_cpu_avx2"),
        (crate::ops::shared::simd::Isa::Sse, "fmod_cpu_sse"),
        (crate::ops::shared::simd::Isa::Avx512, "fmod_cpu_avx512"),
    ] {
        if !isa.host_available() {
            continue;
        }
        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(2)
            .dispatch_mode(DispatchMode::force_schedule(
                (kernel, "1.0.0"),
                ("team2-scalar-cleanup", 2),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let out = Tensor::from_slice(&left)
                .unwrap()
                .fmod(&Tensor::from_slice(&right).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(out[0].to_bits(), (left[0] % 2.0).to_bits());
            assert_eq!(out[width - 1].to_bits(), (left[width - 1] % 2.0).to_bits());
        });

        let path = runtime.selected_paths()[0];
        assert_eq!(path.name, kernel);
        assert_eq!(path.workers(), 2);
        assert_eq!(path.isa(), IsaLane::Scalar);
        assert_eq!(path.tail(), TailStrategy::ScalarCleanup);
        assert_eq!(path.tile_n(), 1);
    }
}
