use crate::kernel::DispatchMode;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

#[test]
#[cfg(feature = "parallel")]
fn scalar_pow_schedule_is_scalar_cleanup() {
    use crate::kernel::{FallbackReason, IsaLane};

    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let values: Vec<f32> = (0..width).map(|index| (index % 7) as f32 + 1.0).collect();
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("pow_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let base = Tensor::from_slice(&values).unwrap();
        let exponent = Tensor::from_slice(&vec![2.0f32; width]).unwrap();
        let out = base.pow(&exponent).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[width - 1], values[width - 1] * values[width - 1]);
    });
    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, "pow_cpu_scalar");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.fallback(), FallbackReason::Force);
}

#[test]
#[cfg(feature = "parallel")]
fn scalar_pow_team_is_scalar_cleanup() {
    use crate::kernel::{FallbackReason, IsaLane};

    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let values: Vec<f32> = (0..width).map(|index| (index % 7) as f32 + 1.0).collect();
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("pow_scalar_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let out = Tensor::from_slice(&values)
            .unwrap()
            .pow_scalar(2.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[width - 1], values[width - 1] * values[width - 1]);
    });
    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, "pow_scalar_cpu_scalar");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.fallback(), FallbackReason::Force);
}

#[test]
#[cfg(feature = "parallel")]
fn parallel_tangent_keeps_exceptional_seeds() {
    use crate::kernel::{FallbackReason, IsaLane, TailStrategy};

    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let mut bases = vec![2.0f32; width];
    let mut exponents = vec![3.0f32; width];
    bases[width - 1] = -0.0;
    exponents[width - 1] = -3.0;
    bases[width / 2] = -0.0;
    exponents[width / 2] = f32::NAN;
    let runtime = Runtime::builder()
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            ("pow_tangents_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let base = Tensor::from_slice(&bases)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let exponent = Tensor::from_slice(&exponents)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        base.pow(&exponent)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&vec![1.0f32; width]).unwrap()),
                ..Default::default()
            })
            .unwrap();
        let exponent_grad = exponent.grad().unwrap().to_vec::<f32>().unwrap();
        let ordinary = 8.0f32 * 2.0f32.ln();
        assert!((exponent_grad[0] - ordinary).abs() < 1e-5);
        assert!(exponent_grad[width / 2].is_nan());
        assert_eq!(exponent_grad[width - 1].to_bits(), f32::INFINITY.to_bits());
        assert_eq!(
            base.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
            12.0f32.to_bits()
        );
    });
    let path = runtime
        .selected_paths()
        .into_iter()
        .find(|path| path.name == "pow_tangents_cpu_scalar")
        .expect("pow tangent schedule");
    assert_eq!(path.configuration().name(), "team2-scalar-cleanup");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.tail(), TailStrategy::ScalarCleanup);
    assert_eq!(path.tile_n(), 1);
    assert_eq!(path.fallback(), FallbackReason::Force);
}
