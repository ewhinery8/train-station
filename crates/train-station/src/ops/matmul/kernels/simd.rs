//! ISA-specialist matmul entry points. Five-loop body lives in `gemm.rs`.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelFeature};
use crate::ops::shared::half_reduce::is_half;
use crate::ops::shared::simd::{
    Isa, IsaFamily, IsaKernel, IsaKernels, impl_isa_kernels, register_isa_specialists,
};
use crate::runtime::RuntimeBuilder;

use crate::ops::matmul::{KERNEL_VERSION, MATMUL, Matmul, MatmulCpuScalarKernel};

/// AVX-512F packed F32 and half matmul. Ascending-K `_mm512_fmadd_ps` chain per output.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulCpuAvx512Kernel;

/// AVX2+FMA3 packed F32 and half matmul. Ascending-K `_mm256_fmadd_ps` chain per output.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulCpuAvx2Kernel;

/// SSE entry for [`Matmul`]: the scalar ascending-K `f32::mul_add` chain per output (FMA3
/// `vfmadd*ss` when present).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulCpuSseKernel;

impl_isa_kernels! {
    attributes: Matmul,
    scalar: MatmulCpuScalarKernel,
    lane: Isa::contraction_lane,
    configurations: super::cpu::matmul_configs,
    run: run,
    kernels: [
        MatmulCpuAvx512Kernel => Isa::Avx512,
        MatmulCpuAvx2Kernel => Isa::Avx2,
        MatmulCpuSseKernel => Isa::Sse,
    ]
}

#[inline(always)]
fn run(isa: Isa, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if is_half(call.inputs()[0].spec().dtype) {
        super::half::run(Some(isa), call)
    } else {
        super::gemm::run_matmul::<f32>(isa, call)
    }
}

pub(in crate::ops::matmul) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_isa_specialists(
        builder,
        IsaKernels {
            family: IsaFamily {
                operation: MATMUL,
                version: KERNEL_VERSION,
                avx2_feature: KernelFeature::new("fma"),
            },
            avx512: IsaKernel {
                name: "matmul_cpu_avx512",
                kernel: MatmulCpuAvx512Kernel,
            },
            avx2: IsaKernel {
                name: "matmul_cpu_avx2",
                kernel: MatmulCpuAvx2Kernel,
            },
            sse: IsaKernel {
                name: "matmul_cpu_sse",
                kernel: MatmulCpuSseKernel,
            },
        },
    )
}
