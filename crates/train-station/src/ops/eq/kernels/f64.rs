//! F64 kernels for `eq`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::EqBody;
use crate::ops::eq::EQ;

crate::elementwise_kernels!(
    compare_f64,
    EqBody,
    EQ,
    "eq_f64",
    EqF64CpuScalarKernel,
    EqF64CpuSseKernel,
    EqF64CpuAvx2Kernel,
    EqF64CpuAvx512Kernel
);
