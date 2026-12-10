//! Out-of-place `silu`. Sign-stable product with sigmoid; `-Inf` is NaN. F32, F64, F16, BF16, C64 and C128 CPU (a complex input that records a gradient is refused, as LibTorch); an integer or Bool input is refused (as LibTorch).

mod kernels;

crate::unary_math! {
    op: Silu,
    install: install_silu,
    identity: SILU,
    name: "silu",
    kernel_version: "1.0.0",
    forward: silu,
    inplace: silu_,
    kernels: [SiluCpuScalarKernel, SiluCpuSseKernel, SiluCpuAvx2Kernel, SiluCpuAvx512Kernel],
    f64_kernels: [SiluF64CpuScalarKernel, SiluF64CpuSseKernel, SiluF64CpuAvx2Kernel, SiluF64CpuAvx512Kernel],
    promote_integers: [complex_forward],
    body: kernels::cpu::SiluBody,
    vjp: input(kernels::cpu::SiluVjpBody),
}
