//! F64 kernels for `gt`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::GtBody;
use crate::ops::gt::GT;

crate::elementwise_kernels!(
    compare_f64,
    GtBody,
    GT,
    "gt_f64",
    GtF64CpuScalarKernel,
    GtF64CpuSseKernel,
    GtF64CpuAvx2Kernel,
    GtF64CpuAvx512Kernel
);
