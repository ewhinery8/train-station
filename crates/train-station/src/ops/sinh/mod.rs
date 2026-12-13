//! Out-of-place unary `sinh`. Matches `torch.sinh` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Sinh,
    install: install_sinh,
    identity: SINH,
    name: "sinh",
    kernel_version: "1.0.0",
    forward: sinh,
    inplace: sinh_,
    kernels: [SinhCpuScalarKernel, SinhCpuSseKernel, SinhCpuAvx2Kernel, SinhCpuAvx512Kernel],
    f64_kernels: [SinhF64CpuScalarKernel, SinhF64CpuSseKernel, SinhF64CpuAvx2Kernel, SinhF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::SinhBody,
    vjp: input(kernels::cpu::SinhVjpBody),
}

pub use kernels::int::{SinhIntCpuAvx2Kernel, SinhIntCpuPortableKernel};
