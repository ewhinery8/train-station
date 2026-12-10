//! Out-of-place unary `acosh`. Matches `torch.acosh` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Acosh,
    install: install_acosh,
    identity: ACOSH,
    name: "acosh",
    kernel_version: "1.0.0",
    forward: acosh,
    inplace: acosh_,
    kernels: [AcoshCpuScalarKernel, AcoshCpuSseKernel, AcoshCpuAvx2Kernel, AcoshCpuAvx512Kernel],
    f64_kernels: [AcoshF64CpuScalarKernel, AcoshF64CpuSseKernel, AcoshF64CpuAvx2Kernel, AcoshF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::AcoshBody,
    vjp: input(kernels::cpu::AcoshVjpBody),
}

pub use kernels::int::{AcoshIntCpuAvx2Kernel, AcoshIntCpuPortableKernel};
