//! F64 kernels for `ge`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::GeBody;
use crate::ops::ge::GE;

crate::elementwise_kernels!(
    compare_f64,
    GeBody,
    GE,
    "ge_f64",
    GeF64CpuScalarKernel,
    GeF64CpuSseKernel,
    GeF64CpuAvx2Kernel,
    GeF64CpuAvx512Kernel
);
