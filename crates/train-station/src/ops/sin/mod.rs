//! Out-of-place unary `sin`. Matches `torch.sin` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;
#[cfg(test)]
mod tests;

crate::unary_math! {
    op: Sin,
    install: install_sin,
    identity: SIN,
    name: "sin",
    kernel_version: "1.0.0",
    forward: sin,
    inplace: sin_,
    kernels: [SinCpuScalarKernel, SinCpuSseKernel, SinCpuAvx2Kernel, SinCpuAvx512Kernel],
    f64_kernels: [SinF64CpuScalarKernel, SinF64CpuSseKernel, SinF64CpuAvx2Kernel, SinF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::SinBody,
    vjp: input(kernels::cpu::SinVjpBody),
}

pub use kernels::int::{SinIntCpuAvx2Kernel, SinIntCpuPortableKernel};
