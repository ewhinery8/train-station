//! Out-of-place unary `exp`. Matches `torch.exp` on F32, F64, F16, BF16, C64 and C128 CPU; a Bool or integer input converts to F32 in the load (the result is F32).

mod kernels;

crate::unary_math! {
    op: Exp,
    install: install_exp,
    identity: EXP,
    name: "exp",
    kernel_version: "1.0.0",
    forward: exp,
    inplace: exp_,
    kernels: [ExpCpuScalarKernel, ExpCpuSseKernel, ExpCpuAvx2Kernel, ExpCpuAvx512Kernel],
    f64_kernels: [ExpF64CpuScalarKernel, ExpF64CpuSseKernel, ExpF64CpuAvx2Kernel, ExpF64CpuAvx512Kernel],
    promote_integers: [in_load int],
    body: kernels::cpu::ExpBody,
    higher_order: true,
    vjp: output(kernels::cpu::ExpVjpBody),
}

pub use kernels::int::{ExpIntCpuAvx2Kernel, ExpIntCpuPortableKernel};
