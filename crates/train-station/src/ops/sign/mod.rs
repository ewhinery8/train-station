//! Out-of-place unary `sign`. Matches `torch.sign` on F32, F64, F16, BF16, the integers `i8`, `i16`, `i32`, `i64`, `u8` and Bool on CPU (wrapping integer arithmetic, no integer gradient).

mod kernels;

crate::unary_math! {
    op: Sign,
    install: install_sign,
    identity: SIGN,
    name: "sign",
    kernel_version: "1.0.0",
    forward: sign,
    inplace: sign_,
    kernels: [SignCpuScalarKernel, SignCpuSseKernel, SignCpuAvx2Kernel, SignCpuAvx512Kernel],
    f64_kernels: [SignF64CpuScalarKernel, SignF64CpuSseKernel, SignF64CpuAvx2Kernel, SignF64CpuAvx512Kernel],
    integers: [int, crate::ops::shared::predicate::REAL_FLOAT_BOOL_INT_DTYPES],
    body: kernels::cpu::SignBody,
    vjp: zeros,
}

pub use kernels::int::{SignIntCpuAvx2Kernel, SignIntCpuPortableKernel, SignIntCpuSseKernel};
