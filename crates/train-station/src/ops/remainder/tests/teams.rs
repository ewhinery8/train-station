//! Forced-team runs of every remainder entry with a late zero divisor.

use super::*;
use crate::DispatchMode;
use crate::kernel::{FallbackReason, IsaLane, TailStrategy};
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};

const KERNELS: [(&str, Option<Isa>); 8] = [
    ("remainder_cpu_scalar", None),
    ("remainder_cpu_sse", Some(Isa::Sse)),
    ("remainder_cpu_avx2", Some(Isa::Avx2)),
    ("remainder_cpu_avx512", Some(Isa::Avx512)),
    ("remainder_f64_cpu_scalar", None),
    ("remainder_f64_cpu_sse", Some(Isa::Sse)),
    ("remainder_f64_cpu_avx2", Some(Isa::Avx2)),
    ("remainder_f64_cpu_avx512", Some(Isa::Avx512)),
];

fn team_run<T: Width>(kernel: &'static str) {
    let width = crate::kernel::ELEMENTWISE_GRAIN * 4 + 3;
    let dividend: Vec<f64> = (0..width).map(|i| (i % 11) as f64 - 5.0).collect();
    let mut divisor: Vec<f64> = (0..width)
        .map(|i| if i % 3 == 0 { 3.0 } else { -2.0 })
        .collect();
    divisor[width - 1] = -0.0;
    divisor[width / 2 + 3] = 0.0;

    let runtime = Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let out = runtime.enter(|| {
        let left = tensor::<T>(&dividend);
        let right = tensor::<T>(&divisor);
        read::<T>(&left.remainder(&right).unwrap())
    });

    for (index, value) in out.iter().enumerate() {
        let divisor = T::of(divisor[index]);
        let expected = T::of(dividend[index]).floor_remainder(divisor);
        if expected.is_nan_value() {
            assert!(value.is_nan_value(), "index {index}");
        } else {
            assert_eq!(value.bits(), expected.bits(), "index {index}");
        }
    }

    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, kernel);
    assert_eq!(path.configuration().name(), "team2-scalar-cleanup");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.tail(), TailStrategy::ScalarCleanup);
    assert_eq!(path.fallback(), FallbackReason::Force);
}

#[test]
fn every_available_entry_runs_the_bound_team_with_a_late_zero_divisor() {
    for (kernel, isa) in KERNELS {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        if kernel.contains("_f64_") {
            team_run::<f64>(kernel);
        } else {
            team_run::<f32>(kernel);
        }
    }
}
