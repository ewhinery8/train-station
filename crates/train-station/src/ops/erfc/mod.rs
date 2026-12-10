//! Out-of-place unary `erfc`. Matches `torch.erfc` on F32, F64, F16 and BF16 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch). Complex is refused.

mod kernels;

crate::unary_math! {
    op: Erfc,
    install: install_erfc,
    identity: ERFC,
    name: "erfc",
    kernel_version: "1.0.0",
    forward: erfc,
    inplace: erfc_,
    kernels: [ErfcCpuScalarKernel, ErfcCpuSseKernel, ErfcCpuAvx2Kernel, ErfcCpuAvx512Kernel],
    f64_kernels: [ErfcF64CpuScalarKernel, ErfcF64CpuSseKernel, ErfcF64CpuAvx2Kernel, ErfcF64CpuAvx512Kernel],
    promote_integers: [in_load_real int],
    body: kernels::cpu::ErfcBody,
    vjp: input(kernels::cpu::ErfcVjpBody),
}

pub use kernels::int::{ErfcIntCpuAvx2Kernel, ErfcIntCpuPortableKernel};
