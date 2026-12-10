//! Out-of-place unary `expm1`. Matches `torch.expm1` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).

mod kernels;

crate::unary_math! {
    op: Expm1,
    install: install_expm1,
    identity: EXPM1,
    name: "expm1",
    kernel_version: "1.0.0",
    forward: expm1,
    inplace: expm1_,
    kernels: [
        Expm1CpuScalarKernel,
        Expm1CpuSseKernel,
        Expm1CpuAvx2Kernel,
        Expm1CpuAvx512Kernel,
    ],
    f64_kernels: [Expm1F64CpuScalarKernel, Expm1F64CpuSseKernel, Expm1F64CpuAvx2Kernel, Expm1F64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::Expm1Body,
    vjp: output(kernels::cpu::Expm1VjpBody),
}

pub use kernels::int::{Expm1IntCpuAvx2Kernel, Expm1IntCpuPortableKernel};
