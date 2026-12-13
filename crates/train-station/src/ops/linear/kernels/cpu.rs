//! ISA entry points for `linear`. The body is the packed GEMM plus a bias epilogue.

use crate::error::TensorError;
use crate::kernel::KernelFeature;
use crate::ops::shared::simd::{
    Isa, IsaFamily, IsaKernel, IsaKernels, impl_isa_kernels, register_isa_specialists,
};
use crate::runtime::RuntimeBuilder;

use crate::ops::linear::{KERNEL_VERSION, LINEAR, Linear, LinearCpuScalarKernel, linear_configs};

/// AVX-512F packed real `linear`; half storage accumulates in F32.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LinearCpuAvx512Kernel;

/// AVX2+FMA3 packed real `linear`; half storage accumulates in F32.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LinearCpuAvx2Kernel;

/// SSE entry for real `linear`, using the scalar ascending-K chain.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LinearCpuSseKernel;

impl_isa_kernels! {
    attributes: Linear,
    scalar: LinearCpuScalarKernel,
    lane: Isa::contraction_lane,
    configurations: linear_configs,
    run: crate::ops::linear::run_real,
    kernels: [
        LinearCpuAvx512Kernel => Isa::Avx512,
        LinearCpuAvx2Kernel => Isa::Avx2,
        LinearCpuSseKernel => Isa::Sse,
    ]
}

pub(in crate::ops::linear) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_isa_specialists(
        builder,
        IsaKernels {
            family: IsaFamily {
                operation: LINEAR,
                version: KERNEL_VERSION,
                avx2_feature: KernelFeature::new("fma"),
            },
            avx512: IsaKernel {
                name: "linear_cpu_avx512",
                kernel: LinearCpuAvx512Kernel,
            },
            avx2: IsaKernel {
                name: "linear_cpu_avx2",
                kernel: LinearCpuAvx2Kernel,
            },
            sse: IsaKernel {
                name: "linear_cpu_sse",
                kernel: LinearCpuSseKernel,
            },
        },
    )
}
