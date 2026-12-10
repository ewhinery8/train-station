//! F64 kernels for float `div_trunc`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::DivTruncBody;
use crate::ops::div_trunc::DIV_TRUNC;

crate::elementwise_kernels!(
    binary_f64,
    DivTruncBody,
    DIV_TRUNC,
    "div_trunc_f64",
    DivTruncF64CpuScalarKernel,
    DivTruncF64CpuSseKernel,
    DivTruncF64CpuAvx2Kernel,
    DivTruncF64CpuAvx512Kernel
);
