//! F64 kernels for `square`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::SquareBody;
use crate::ops::square::SQUARE;

crate::elementwise_kernels!(
    unary_f64,
    SquareBody,
    SQUARE,
    "square_f64",
    SquareF64CpuScalarKernel,
    SquareF64CpuSseKernel,
    SquareF64CpuAvx2Kernel,
    SquareF64CpuAvx512Kernel
);
