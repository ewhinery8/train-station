//! F64 kernels for `ne`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::NeBody;
use crate::ops::ne::NE;

crate::elementwise_kernels!(
    compare_f64,
    NeBody,
    NE,
    "ne_f64",
    NeF64CpuScalarKernel,
    NeF64CpuSseKernel,
    NeF64CpuAvx2Kernel,
    NeF64CpuAvx512Kernel
);
