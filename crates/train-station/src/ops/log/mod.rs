//! Out-of-place unary `log`. Matches `torch.log` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

crate::unary_math! {
    op: Log,
    install: install_log,
    identity: LOG,
    name: "log",
    kernel_version: "1.0.0",
    forward: log,
    inplace: log_,
    kernels: [LogCpuScalarKernel, LogCpuSseKernel, LogCpuAvx2Kernel, LogCpuAvx512Kernel],
    f64_kernels: [LogF64CpuScalarKernel, LogF64CpuSseKernel, LogF64CpuAvx2Kernel, LogF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::LogBody,
    vjp: input(kernels::cpu::LogVjpBody),
}

pub use kernels::int::{LogIntCpuAvx2Kernel, LogIntCpuPortableKernel};

mod kernels;
#[cfg(test)]
mod tests;
