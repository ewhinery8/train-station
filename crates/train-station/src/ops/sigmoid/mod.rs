//! Out-of-place `sigmoid`. Sign-stable `exp` formula; see `math_act::sigmoid_lanes`. F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (functional only, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Sigmoid,
    install: install_sigmoid,
    identity: SIGMOID,
    name: "sigmoid",
    kernel_version: "1.0.0",
    forward: sigmoid,
    inplace: sigmoid_,
    kernels: [
        SigmoidCpuScalarKernel,
        SigmoidCpuSseKernel,
        SigmoidCpuAvx2Kernel,
        SigmoidCpuAvx512Kernel,
    ],
    f64_kernels: [SigmoidF64CpuScalarKernel, SigmoidF64CpuSseKernel, SigmoidF64CpuAvx2Kernel, SigmoidF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::SigmoidBody,
    vjp: input(kernels::cpu::SigmoidVjpBody),
}

pub use kernels::int::{SigmoidIntCpuAvx2Kernel, SigmoidIntCpuPortableKernel};
