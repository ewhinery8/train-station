//! Out-of-place unary `rsqrt`. Matches `torch.rsqrt` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

crate::unary_math! {
    op: Rsqrt,
    install: install_rsqrt,
    identity: RSQRT,
    name: "rsqrt",
    kernel_version: "1.0.0",
    forward: rsqrt,
    inplace: rsqrt_,
    kernels: [
        RsqrtCpuScalarKernel,
        RsqrtCpuSseKernel,
        RsqrtCpuAvx2Kernel,
        RsqrtCpuAvx512Kernel,
    ],
    f64_kernels: [RsqrtF64CpuScalarKernel, RsqrtF64CpuSseKernel, RsqrtF64CpuAvx2Kernel, RsqrtF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::RsqrtBody,
    vjp: input(kernels::cpu::RsqrtVjpBody),
}

pub use kernels::int::{RsqrtIntCpuAvx2Kernel, RsqrtIntCpuPortableKernel};

mod kernels;
#[cfg(test)]
mod tests;
