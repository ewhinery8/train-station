//! F64 forward lanes over the shared extrema body.

use crate::ops::minimum::MINIMUM;
use crate::ops::minimum::kernels::cpu::MinimumBody;

crate::elementwise_kernels!(
    binary_f64,
    MinimumBody,
    MINIMUM,
    "minimum_f64",
    MinimumF64CpuScalarKernel,
    MinimumF64CpuSseKernel,
    MinimumF64CpuAvx2Kernel,
    MinimumF64CpuAvx512Kernel
);
