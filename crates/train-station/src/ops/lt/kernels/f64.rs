//! F64 kernels for `lt`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::LtBody;
use crate::ops::lt::LT;

crate::elementwise_kernels!(
    compare_f64,
    LtBody,
    LT,
    "lt_f64",
    LtF64CpuScalarKernel,
    LtF64CpuSseKernel,
    LtF64CpuAvx2Kernel,
    LtF64CpuAvx512Kernel
);
