//! Out-of-place unary `atanh`. Matches `torch.atanh` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Atanh,
    install: install_atanh,
    identity: ATANH,
    name: "atanh",
    kernel_version: "1.0.0",
    forward: atanh,
    inplace: atanh_,
    kernels: [AtanhCpuScalarKernel, AtanhCpuSseKernel, AtanhCpuAvx2Kernel, AtanhCpuAvx512Kernel],
    f64_kernels: [AtanhF64CpuScalarKernel, AtanhF64CpuSseKernel, AtanhF64CpuAvx2Kernel, AtanhF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::AtanhBody,
    vjp: input(kernels::cpu::AtanhVjpBody),
}

pub use kernels::int::{AtanhIntCpuAvx2Kernel, AtanhIntCpuPortableKernel};
