//! Out-of-place unary `log10`. Matches `torch.log10` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

crate::unary_math! {
    op: Log10,
    install: install_log10,
    identity: LOG10,
    name: "log10",
    kernel_version: "1.0.0",
    forward: log10,
    inplace: log10_,
    kernels: [
        Log10CpuScalarKernel,
        Log10CpuSseKernel,
        Log10CpuAvx2Kernel,
        Log10CpuAvx512Kernel,
    ],
    f64_kernels: [Log10F64CpuScalarKernel, Log10F64CpuSseKernel, Log10F64CpuAvx2Kernel, Log10F64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::Log10Body,
    vjp: input(kernels::cpu::Log10VjpBody),
}

pub use kernels::int::{Log10IntCpuAvx2Kernel, Log10IntCpuPortableKernel};

mod kernels;
#[cfg(test)]
mod tests;
