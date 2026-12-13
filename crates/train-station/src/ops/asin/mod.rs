//! Out-of-place unary `asin`. Matches `torch.asin` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Asin,
    install: install_asin,
    identity: ASIN,
    name: "asin",
    kernel_version: "1.0.0",
    forward: asin,
    inplace: asin_,
    kernels: [AsinCpuScalarKernel, AsinCpuSseKernel, AsinCpuAvx2Kernel, AsinCpuAvx512Kernel],
    f64_kernels: [AsinF64CpuScalarKernel, AsinF64CpuSseKernel, AsinF64CpuAvx2Kernel, AsinF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::AsinBody,
    vjp: input(kernels::cpu::AsinVjpBody),
}

pub use kernels::int::{AsinIntCpuAvx2Kernel, AsinIntCpuPortableKernel};
