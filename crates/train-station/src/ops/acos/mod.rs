//! Out-of-place unary `acos`. Matches `torch.acos` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Acos,
    install: install_acos,
    identity: ACOS,
    name: "acos",
    kernel_version: "1.0.0",
    forward: acos,
    inplace: acos_,
    kernels: [AcosCpuScalarKernel, AcosCpuSseKernel, AcosCpuAvx2Kernel, AcosCpuAvx512Kernel],
    f64_kernels: [AcosF64CpuScalarKernel, AcosF64CpuSseKernel, AcosF64CpuAvx2Kernel, AcosF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::AcosBody,
    vjp: input(kernels::cpu::AcosVjpBody),
}

pub use kernels::int::{AcosIntCpuAvx2Kernel, AcosIntCpuPortableKernel};
