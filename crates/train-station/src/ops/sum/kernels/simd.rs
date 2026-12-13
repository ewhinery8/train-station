//! AVX-512 / AVX2 / SSE leaves for the canonical sum tree.

use crate::error::TensorError;
use crate::kernel::{KernelCall, reduction_tree};
use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::simd::{
    Isa, IsaFamily, IsaKernel, IsaKernels, impl_isa_kernels, register_isa_specialists,
};
use crate::runtime::RuntimeBuilder;

use crate::ops::sum::{KERNEL_VERSION, SUM, SumCpuScalarKernel};

/// AVX-512F packed F32 sum. Four accumulator registers of 16 lanes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumCpuAvx512Kernel;

/// AVX2 packed F32 sum. Eight accumulator registers of 8 lanes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumCpuAvx2Kernel;

/// SSE2 packed F32 sum. Sixteen accumulator registers of 4 lanes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumCpuSseKernel;

impl_isa_kernels! {
    attributes: (),
    scalar: SumCpuScalarKernel,
    lane: Isa::lane,
    configurations: reduction_tree,
    run: run,
    kernels: [
        SumCpuAvx512Kernel => Isa::Avx512,
        SumCpuAvx2Kernel => Isa::Avx2,
        SumCpuSseKernel => Isa::Sse,
    ]
}

/// The canonical lane tree of the named ISA.
fn run(isa: Isa, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let leaf = match isa {
        Isa::Avx512 => LeafKind::Avx512,
        Isa::Avx2 => LeafKind::Avx2,
        Isa::Sse => LeafKind::Sse,
    };
    super::cpu::execute_sum(call, leaf)
}

pub(in crate::ops::sum) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_isa_specialists(
        builder,
        IsaKernels {
            family: IsaFamily {
                operation: SUM,
                version: KERNEL_VERSION,
                avx2_feature: Isa::Avx2.feature(),
            },
            avx512: IsaKernel {
                name: "sum_cpu_avx512",
                kernel: SumCpuAvx512Kernel,
            },
            avx2: IsaKernel {
                name: "sum_cpu_avx2",
                kernel: SumCpuAvx2Kernel,
            },
            sse: IsaKernel {
                name: "sum_cpu_sse",
                kernel: SumCpuSseKernel,
            },
        },
    )
}
