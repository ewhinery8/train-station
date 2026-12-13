//! Out-of-place unary `erf`. Matches `torch.erf` on F32, F64, F16 and BF16 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch). Complex is refused.

mod kernels;

crate::unary_math! {
    op: Erf,
    install: install_erf,
    identity: ERF,
    name: "erf",
    kernel_version: "1.0.0",
    forward: erf,
    inplace: erf_,
    kernels: [ErfCpuScalarKernel, ErfCpuSseKernel, ErfCpuAvx2Kernel, ErfCpuAvx512Kernel],
    f64_kernels: [ErfF64CpuScalarKernel, ErfF64CpuSseKernel, ErfF64CpuAvx2Kernel, ErfF64CpuAvx512Kernel],
    promote_integers: [in_load_real int],
    body: kernels::cpu::ErfBody,
    vjp: input(kernels::cpu::ErfVjpBody),
}

pub use kernels::int::{ErfIntCpuAvx2Kernel, ErfIntCpuPortableKernel};
