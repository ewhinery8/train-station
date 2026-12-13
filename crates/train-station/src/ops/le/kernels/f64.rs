//! F64 kernels for `le`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::LeBody;
use crate::ops::le::LE;

crate::elementwise_kernels!(
    compare_f64,
    LeBody,
    LE,
    "le_f64",
    LeF64CpuScalarKernel,
    LeF64CpuSseKernel,
    LeF64CpuAvx2Kernel,
    LeF64CpuAvx512Kernel
);
