//! Out-of-place unary `log2`. Matches `torch.log2` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).
//! Total on contents: a value outside the domain is the IEEE result, as in PyTorch (see
//! `domain_ieee_tests`).

mod kernels;

crate::unary_math! {
    op: Log2,
    install: install_log2,
    identity: LOG2,
    name: "log2",
    kernel_version: "1.0.0",
    forward: log2,
    inplace: log2_,
    kernels: [Log2CpuScalarKernel, Log2CpuSseKernel, Log2CpuAvx2Kernel, Log2CpuAvx512Kernel],
    f64_kernels: [Log2F64CpuScalarKernel, Log2F64CpuSseKernel, Log2F64CpuAvx2Kernel, Log2F64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::Log2Body,
    vjp: input(kernels::cpu::Log2VjpBody),
}

pub use kernels::int::{Log2IntCpuAvx2Kernel, Log2IntCpuPortableKernel};
