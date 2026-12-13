//! Out-of-place unary `cosh`. Matches `torch.cosh` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Cosh,
    install: install_cosh,
    identity: COSH,
    name: "cosh",
    kernel_version: "1.0.0",
    forward: cosh,
    inplace: cosh_,
    kernels: [CoshCpuScalarKernel, CoshCpuSseKernel, CoshCpuAvx2Kernel, CoshCpuAvx512Kernel],
    f64_kernels: [CoshF64CpuScalarKernel, CoshF64CpuSseKernel, CoshF64CpuAvx2Kernel, CoshF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::CoshBody,
    vjp: input(kernels::cpu::CoshVjpBody),
}

pub use kernels::int::{CoshIntCpuAvx2Kernel, CoshIntCpuPortableKernel};
