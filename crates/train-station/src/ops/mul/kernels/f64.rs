//! F64 kernels for `mul`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::MulBody;
use crate::ops::mul::MUL;

crate::elementwise_kernels!(
    binary_f64_packed_nan,
    MulBody,
    MUL,
    "mul_f64",
    MulF64CpuScalarKernel,
    MulF64CpuSseKernel,
    MulF64CpuAvx2Kernel,
    MulF64CpuAvx512Kernel,
    "1.0.0"
);
