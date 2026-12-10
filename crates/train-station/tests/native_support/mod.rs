//! Shared fixtures of the native emitter tests: runtimes, tensors and bit views.
use std::sync::Arc;

use train_station::{
    BuiltinCpuProvider, CompileLimits, CompileOptions, CpuExecutionOptions, CpuExecutor,
    CpuFeatures, CpuThreading, NativeAddMulProvider, NativeTier, Runtime, RuntimeBuilder, Tensor,
};

/// Features the host offers without AVX-512, which the emitter never uses.
pub fn host() -> CpuFeatures {
    CpuFeatures::detect().with_avx512f(false)
}

pub fn builder(features: CpuFeatures) -> RuntimeBuilder {
    builder_with_workers(features, 1)
}

/// One worker is caller-only; more allow library helper threads where the build has them.
pub fn builder_with_workers(features: CpuFeatures, workers: u32) -> RuntimeBuilder {
    let mut options = CpuExecutionOptions::new().with_max_workers(workers);
    if workers == 1 {
        options = options.with_threading(CpuThreading::CallerOnly);
    }

    Runtime::builder()
        .cpu_features(features)
        .cpu_executor(Arc::new(CpuExecutor::try_new(options.clone()).unwrap()))
        .cpu_execution(options)
        .dispatch_trace_limit(256)
        .install(BuiltinCpuProvider)
        .unwrap()
}

pub fn runtime(provider: &NativeAddMulProvider, features: CpuFeatures) -> Runtime {
    builder(features)
        .install(provider.clone())
        .unwrap()
        .build()
        .unwrap()
}

/// Every tier the host can run, with the tier its mask must select.
#[allow(dead_code)]
pub fn tiers() -> Vec<(CpuFeatures, NativeTier)> {
    let mut tiers = Vec::new();
    if host().sse2() {
        tiers.push((CpuFeatures::none().with_sse2(true), NativeTier::Sse2));
    }
    if host().avx2() {
        tiers.push((host(), NativeTier::Avx2));
    }

    tiers
}

pub fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

pub fn ramp(shape: &[usize], scale: f32) -> Tensor {
    Tensor::from_iter(
        (0..shape.iter().product::<usize>()).map(|index| index as f32 * scale - 1.0),
        shape,
    )
    .unwrap()
}

pub fn operands(shape: &[usize]) -> [Tensor; 3] {
    [ramp(shape, 0.25), ramp(shape, -0.5), ramp(shape, 0.125)]
}

/// The strict reference of every check: the ordinary eager composition.
pub fn eager(x: &Tensor, y: &Tensor, z: &Tensor) -> Vec<u32> {
    bits(&x.add(y).unwrap().mul(z).unwrap())
}

#[allow(dead_code)]
pub fn everything_served() -> CompileOptions {
    CompileOptions::new().limits(CompileLimits {
        min_elements: 1,
        ..CompileLimits::DEFAULT
    })
}

pub fn rank_two() -> NativeAddMulProvider {
    NativeAddMulProvider::try_new(2).unwrap()
}
