//! Out-of-place unary `atan`. Matches `torch.atan` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Atan,
    install: install_atan,
    identity: ATAN,
    name: "atan",
    kernel_version: "1.0.0",
    forward: atan,
    inplace: atan_,
    kernels: [AtanCpuScalarKernel, AtanCpuSseKernel, AtanCpuAvx2Kernel, AtanCpuAvx512Kernel],
    f64_kernels: [AtanF64CpuScalarKernel, AtanF64CpuSseKernel, AtanF64CpuAvx2Kernel, AtanF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::AtanBody,
    vjp: input(kernels::cpu::AtanVjpBody),
}

pub use kernels::int::{AtanIntCpuAvx2Kernel, AtanIntCpuPortableKernel};
