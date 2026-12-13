//! F64 forward lanes; F32 and half share the existing CPU family.

use super::cpu::LogAddExpBody;
use crate::ops::logaddexp::LOGADDEXP;

crate::elementwise_kernels!(
    binary_f64,
    LogAddExpBody,
    LOGADDEXP,
    "logaddexp_f64",
    LogAddExpF64CpuScalarKernel,
    LogAddExpF64CpuSseKernel,
    LogAddExpF64CpuAvx2Kernel,
    LogAddExpF64CpuAvx512Kernel
);
