//! Out-of-place unary `cos`. Matches `torch.cos` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Cos,
    install: install_cos,
    identity: COS,
    name: "cos",
    kernel_version: "1.0.0",
    forward: cos,
    inplace: cos_,
    kernels: [CosCpuScalarKernel, CosCpuSseKernel, CosCpuAvx2Kernel, CosCpuAvx512Kernel],
    f64_kernels: [CosF64CpuScalarKernel, CosF64CpuSseKernel, CosF64CpuAvx2Kernel, CosF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::CosBody,
    vjp: input(kernels::cpu::CosVjpBody),
}

pub use kernels::int::{CosIntCpuAvx2Kernel, CosIntCpuPortableKernel};
