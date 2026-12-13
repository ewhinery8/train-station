//! Out-of-place `relu`. The subgradient at 0 is 0. F32, F64, F16, BF16 and the integers `i8`, `i16`, `i32`, `i64`, `u8` on CPU (an integer keeps its dtype; no integer gradient); Bool, `u16`, `u32`, `u64` and complex are refused (as LibTorch).

crate::unary_math! {
    op: Relu,
    install: install_relu,
    identity: RELU,
    name: "relu",
    kernel_version: "1.0.0",
    forward: relu,
    inplace: relu_,
    kernels: [ReluCpuScalarKernel, ReluCpuSseKernel, ReluCpuAvx2Kernel, ReluCpuAvx512Kernel],
    f64_kernels: [ReluF64CpuScalarKernel, ReluF64CpuSseKernel, ReluF64CpuAvx2Kernel, ReluF64CpuAvx512Kernel],
    integers: [int, crate::ops::shared::predicate::REAL_FLOAT_SIGNED_INT_DTYPES],
    body: kernels::cpu::ReluBody,
    vjp: input(kernels::cpu::ReluVjpBody),
}

pub use kernels::int::{ReluIntCpuAvx2Kernel, ReluIntCpuPortableKernel, ReluIntCpuSseKernel};

mod kernels;
#[cfg(test)]
mod tests;
