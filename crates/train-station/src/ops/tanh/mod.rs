//! Out-of-place unary `tanh`. Matches `torch.tanh` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32, as LibTorch).

mod kernels;

crate::unary_math! {
    op: Tanh,
    install: install_tanh,
    identity: TANH,
    name: "tanh",
    kernel_version: "1.0.0",
    forward: tanh,
    inplace: tanh_,
    kernels: [TanhCpuScalarKernel, TanhCpuSseKernel, TanhCpuAvx2Kernel, TanhCpuAvx512Kernel],
    f64_kernels: [TanhF64CpuScalarKernel, TanhF64CpuSseKernel, TanhF64CpuAvx2Kernel, TanhF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::TanhBody,
    vjp: input(kernels::cpu::TanhVjpBody),
}

pub use kernels::int::{TanhIntCpuAvx2Kernel, TanhIntCpuPortableKernel};
