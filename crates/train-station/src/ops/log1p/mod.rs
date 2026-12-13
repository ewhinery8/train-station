//! Out-of-place unary `log1p`. Matches `torch.log1p` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

mod kernels;

crate::unary_math! {
    op: Log1p,
    install: install_log1p,
    identity: LOG1P,
    name: "log1p",
    kernel_version: "1.0.0",
    forward: log1p,
    inplace: log1p_,
    kernels: [
        Log1pCpuScalarKernel,
        Log1pCpuSseKernel,
        Log1pCpuAvx2Kernel,
        Log1pCpuAvx512Kernel,
    ],
    f64_kernels: [Log1pF64CpuScalarKernel, Log1pF64CpuSseKernel, Log1pF64CpuAvx2Kernel, Log1pF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::Log1pBody,
    vjp: input(kernels::cpu::Log1pVjpBody),
}

pub use kernels::int::{Log1pIntCpuAvx2Kernel, Log1pIntCpuPortableKernel};
