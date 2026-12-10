//! Out-of-place unary `reciprocal`. Matches `torch.reciprocal` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input (the ten integer dtypes, 128-bit included) converts to F32 in the load, round to nearest even, and the result is F32, as LibTorch.
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

crate::unary_math! {
    op: Reciprocal,
    install: install_reciprocal,
    identity: RECIPROCAL,
    name: "reciprocal",
    kernel_version: "1.0.0",
    forward: reciprocal,
    inplace: reciprocal_,
    kernels: [
        ReciprocalCpuScalarKernel,
        ReciprocalCpuSseKernel,
        ReciprocalCpuAvx2Kernel,
        ReciprocalCpuAvx512Kernel,
    ],
    f64_kernels: [ReciprocalF64CpuScalarKernel, ReciprocalF64CpuSseKernel, ReciprocalF64CpuAvx2Kernel, ReciprocalF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::ReciprocalBody,
    vjp: input(kernels::cpu::ReciprocalVjpBody),
}

pub use kernels::int::{ReciprocalIntCpuAvx2Kernel, ReciprocalIntCpuPortableKernel};

mod kernels;
#[cfg(test)]
mod tests;
