//! Out-of-place unary `sqrt`. Matches `torch.sqrt` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

crate::unary_math! {
    op: Sqrt,
    install: install_sqrt,
    identity: SQRT,
    name: "sqrt",
    kernel_version: "1.0.0",
    forward: sqrt,
    inplace: sqrt_,
    kernels: [SqrtCpuScalarKernel, SqrtCpuSseKernel, SqrtCpuAvx2Kernel, SqrtCpuAvx512Kernel],
    f64_kernels: [SqrtF64CpuScalarKernel, SqrtF64CpuSseKernel, SqrtF64CpuAvx2Kernel, SqrtF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::SqrtBody,
    vjp: output(kernels::cpu::SqrtVjpBody),
}

pub use kernels::int::{SqrtIntCpuAvx2Kernel, SqrtIntCpuPortableKernel};

mod kernels;
#[cfg(test)]
mod tests;
