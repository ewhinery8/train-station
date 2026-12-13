//! ISA entry points for `bmm`. The five-loop body is matmul's packed GEMM.

use crate::error::TensorError;
use crate::kernel::KernelFeature;
use crate::ops::shared::simd::{
    Isa, IsaFamily, IsaKernel, IsaKernels, impl_isa_kernels, register_isa_specialists,
};
use crate::runtime::RuntimeBuilder;

use crate::ops::bmm::{BMM, Bmm, BmmCpuScalarKernel, KERNEL_VERSION};

/// AVX-512F packed real `bmm`; half storage accumulates in F32.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BmmCpuAvx512Kernel;

/// AVX2+FMA3 packed real `bmm`; half storage accumulates in F32.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BmmCpuAvx2Kernel;

/// SSE entry for real `bmm`, using the scalar ascending-K chain.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BmmCpuSseKernel;

impl_isa_kernels! {
    attributes: Bmm,
    scalar: BmmCpuScalarKernel,
    lane: Isa::contraction_lane,
    configurations: crate::ops::matmul::contraction_configs,
    run: crate::ops::matmul::run_bmm_packed,
    kernels: [
        BmmCpuAvx512Kernel => Isa::Avx512,
        BmmCpuAvx2Kernel => Isa::Avx2,
        BmmCpuSseKernel => Isa::Sse,
    ]
}

pub(in crate::ops::bmm) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_isa_specialists(
        builder,
        IsaKernels {
            family: IsaFamily {
                operation: BMM,
                version: KERNEL_VERSION,
                avx2_feature: KernelFeature::new("fma"),
            },
            avx512: IsaKernel {
                name: "bmm_cpu_avx512",
                kernel: BmmCpuAvx512Kernel,
            },
            avx2: IsaKernel {
                name: "bmm_cpu_avx2",
                kernel: BmmCpuAvx2Kernel,
            },
            sse: IsaKernel {
                name: "bmm_cpu_sse",
                kernel: BmmCpuSseKernel,
            },
        },
    )
}
