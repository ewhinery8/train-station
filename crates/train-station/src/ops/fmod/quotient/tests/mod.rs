use super::divisor_cotangent;
use crate::DispatchMode;
use crate::kernel::{FallbackReason, IsaLane, TailStrategy};
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

#[test]
#[cfg(feature = "parallel")]
fn parallel_cotangent_matches_trunc_and_a_late_zero_divisor_is_infinite() {
    let width = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let left: Vec<f32> = (0..width).map(|index| (index % 5) as f32 - 2.0).collect();
    let right = vec![3.0f32; width];
    let seed = vec![1.0f32; width];

    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("fmod_cotangent_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let out = divisor_cotangent(
            &Tensor::from_slice(&seed).unwrap(),
            &Tensor::from_slice(&left).unwrap(),
            &Tensor::from_slice(&right).unwrap(),
        )
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

        let expected = (-seed[width - 1]) * (left[width - 1] / right[width - 1]).trunc();
        assert_eq!(out[0].to_bits(), (-(left[0] / 3.0).trunc()).to_bits());
        assert_eq!(out[width - 1].to_bits(), expected.to_bits());

        let mut late = right.clone();
        late[width - 1] = -0.0;
        let out = divisor_cotangent(
            &Tensor::from_slice(&seed).unwrap(),
            &Tensor::from_slice(&left).unwrap(),
            &Tensor::from_slice(&late).unwrap(),
        )
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

        // `-seed * trunc(left / -0)`: the quotient of a negative dividend is `+inf`.
        let quotient = (left[width - 1] / -0.0f32).trunc();
        assert_eq!(
            out[width - 1].to_bits(),
            (-seed[width - 1] * quotient).to_bits()
        );
        assert_eq!(out[0].to_bits(), (-(left[0] / 3.0).trunc()).to_bits());
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, "fmod_cotangent_cpu_scalar");
    assert_eq!(path.configuration().name(), "team2-scalar-cleanup");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.tail(), TailStrategy::ScalarCleanup);
    assert_eq!(path.tile_n(), 1);
    assert_eq!(path.fallback(), FallbackReason::Force);
}
