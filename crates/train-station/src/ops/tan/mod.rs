//! Out-of-place unary `tan`. Matches `torch.tan` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Tan,
    install: install_tan,
    identity: TAN,
    name: "tan",
    kernel_version: "1.0.0",
    forward: tan,
    inplace: tan_,
    kernels: [TanCpuScalarKernel, TanCpuSseKernel, TanCpuAvx2Kernel, TanCpuAvx512Kernel],
    f64_kernels: [TanF64CpuScalarKernel, TanF64CpuSseKernel, TanF64CpuAvx2Kernel, TanF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::TanBody,
    vjp: output(kernels::cpu::TanVjpBody),
}

pub use kernels::int::{TanIntCpuAvx2Kernel, TanIntCpuPortableKernel};
