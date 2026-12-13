//! Out-of-place unary `abs`. Matches `torch.abs` on F32, F64, F16, BF16, C64 and C128 (a real result) and the integers `i8`, `i16`, `i32`, `i64`, `u8` on CPU (wrapping integer arithmetic, no integer gradient).

mod kernels;

crate::unary_math! {
    op: Abs,
    install: install_abs,
    identity: ABS,
    name: "abs",
    kernel_version: "1.0.0",
    forward: abs,
    inplace: abs_,
    kernels: [AbsCpuScalarKernel, AbsCpuSseKernel, AbsCpuAvx2Kernel, AbsCpuAvx512Kernel],
    f64_kernels: [AbsF64CpuScalarKernel, AbsF64CpuSseKernel, AbsF64CpuAvx2Kernel, AbsF64CpuAvx512Kernel],
    integers: [int, crate::ops::shared::predicate::REAL_FLOAT_SIGNED_INT_COMPLEX_DTYPES],
    body: kernels::cpu::AbsBody,
    vjp: input(kernels::cpu::AbsVjpBody),
}

pub use kernels::int::{AbsIntCpuAvx2Kernel, AbsIntCpuPortableKernel, AbsIntCpuSseKernel};
