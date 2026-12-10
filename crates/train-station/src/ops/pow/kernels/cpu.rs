//! Binary `pow` ISA kernels.

use crate::ops::pow::POW;
use crate::ops::pow::body::PowBody;

crate::elementwise_kernels!(
    binary_half,
    PowBody,
    POW,
    "pow",
    PowCpuScalarKernel,
    PowCpuSseKernel,
    PowCpuAvx2Kernel,
    PowCpuAvx512Kernel,
    "1.0.0"
);
