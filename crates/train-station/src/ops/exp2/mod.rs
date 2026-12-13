//! Out-of-place unary `exp2`. Matches `torch.exp2` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).

mod kernels;

crate::unary_math! {
    op: Exp2,
    install: install_exp2,
    identity: EXP2,
    name: "exp2",
    kernel_version: "1.0.0",
    forward: exp2,
    inplace: exp2_,
    kernels: [Exp2CpuScalarKernel, Exp2CpuSseKernel, Exp2CpuAvx2Kernel, Exp2CpuAvx512Kernel],
    f64_kernels: [Exp2F64CpuScalarKernel, Exp2F64CpuSseKernel, Exp2F64CpuAvx2Kernel, Exp2F64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::Exp2Body,
    vjp: output(kernels::cpu::Exp2VjpBody),
}

pub use kernels::int::{Exp2IntCpuAvx2Kernel, Exp2IntCpuPortableKernel};
