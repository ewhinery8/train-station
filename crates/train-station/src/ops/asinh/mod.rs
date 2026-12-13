//! Out-of-place unary `asinh`. Matches `torch.asinh` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Asinh,
    install: install_asinh,
    identity: ASINH,
    name: "asinh",
    kernel_version: "1.0.0",
    forward: asinh,
    inplace: asinh_,
    kernels: [AsinhCpuScalarKernel, AsinhCpuSseKernel, AsinhCpuAvx2Kernel, AsinhCpuAvx512Kernel],
    f64_kernels: [AsinhF64CpuScalarKernel, AsinhF64CpuSseKernel, AsinhF64CpuAvx2Kernel, AsinhF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::AsinhBody,
    vjp: input(kernels::cpu::AsinhVjpBody),
}

pub use kernels::int::{AsinhIntCpuAvx2Kernel, AsinhIntCpuPortableKernel};
