//! F64 forward lanes over the shared extrema body.

use crate::ops::maximum::MAXIMUM;
use crate::ops::maximum::kernels::cpu::MaximumBody;

crate::elementwise_kernels!(
    binary_f64,
    MaximumBody,
    MAXIMUM,
    "maximum_f64",
    MaximumF64CpuScalarKernel,
    MaximumF64CpuSseKernel,
    MaximumF64CpuAvx2Kernel,
    MaximumF64CpuAvx512Kernel
);
