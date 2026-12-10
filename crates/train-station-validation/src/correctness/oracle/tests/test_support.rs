//! Helpers shared by the seeded sweep tests: per-ISA runtimes, bit comparison, a
//! reproducible random source and the environment knob that scales sweep density.

use train_station::{BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, CpuThreading, Runtime};

/// Whether a sweep runtime may hold a team grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in super::super) enum Threading {
    /// The runtime's default threading.
    Default,
    /// Everything stays on the caller, so the sweep never holds a team grant that the
    /// worker-split tests of other operations need.
    CallerOnly,
}

pub(in super::super) fn runtime_with(features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .cpu_features(features)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn caller_only_runtime(features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// Scalar first, then the SSE2, AVX2+FMA and (on a capable host) AVX-512 bodies it can execute.
pub(in super::super) fn isas(threading: Threading) -> Vec<(&'static str, Runtime)> {
    let host = CpuFeatures::detect();
    let build = |features: CpuFeatures| match threading {
        Threading::Default => runtime_with(features),
        Threading::CallerOnly => caller_only_runtime(features),
    };

    let mut out = vec![("scalar", build(CpuFeatures::none()))];
    if host.sse2() {
        out.push(("sse2", build(CpuFeatures::none().with_sse2(true))));
    }

    if host.avx2() && host.fma() {
        let avx2 = CpuFeatures::none()
            .with_sse2(true)
            .with_avx2(true)
            .with_fma(true);
        out.push(("avx2", build(avx2)));

        if host.avx512f() {
            out.push(("avx512", build(avx2.with_avx512f(true))));
        }
    }

    out
}

pub(in super::super) fn same_bits(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

/// The sweep knob `name` (a positive integer in the environment), or `default`.
pub(in super::super) fn sweep_knob(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|text| text.parse().ok())
        .filter(|value| *value >= 1)
        .unwrap_or(default)
}

/// xorshift64, so sweeps are reproducible without a dependency.
pub(in super::super) struct Random(pub(in super::super) u64);

impl Random {
    pub(in super::super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(in super::super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Signed value with `10^exponent` magnitude, exponent uniform in `[low, high]`.
    pub(in super::super) fn decade(&mut self, low: f64, high: f64) -> f32 {
        let magnitude = 10f64.powf(low + (high - low) * self.unit()) as f32;
        if self.next() & 1 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }
}
