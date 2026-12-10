//! Double-precision power over the shared broadcast and stride drivers.

use super::dtyped::PowBody;
use crate::ops::pow::POW;

crate::elementwise_kernels!(
    binary_f64,
    PowBody,
    POW,
    "pow_f64",
    PowF64CpuScalarKernel,
    PowF64CpuSseKernel,
    PowF64CpuAvx2Kernel,
    PowF64CpuAvx512Kernel
);
