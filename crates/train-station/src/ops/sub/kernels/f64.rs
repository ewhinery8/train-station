//! F64 kernels for `sub`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::SubBody;
use crate::ops::sub::SUB;

crate::elementwise_kernels!(
    binary_f64,
    SubBody,
    SUB,
    "sub_f64",
    SubF64CpuScalarKernel,
    SubF64CpuSseKernel,
    SubF64CpuAvx2Kernel,
    SubF64CpuAvx512Kernel
);
