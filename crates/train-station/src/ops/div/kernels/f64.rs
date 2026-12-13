//! F64 kernels for `div`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::DivBody;
use crate::ops::div::DIV;

crate::elementwise_kernels!(
    binary_f64,
    DivBody,
    DIV,
    "div_f64",
    DivF64CpuScalarKernel,
    DivF64CpuSseKernel,
    DivF64CpuAvx2Kernel,
    DivF64CpuAvx512Kernel
);
