//! F64 forward lanes; the F32 and half lanes share the existing CPU family.

use super::cpu::Atan2Body;
use crate::ops::atan2::ATAN2;

crate::elementwise_kernels!(
    binary_f64,
    Atan2Body,
    ATAN2,
    "atan2_f64",
    Atan2F64CpuScalarKernel,
    Atan2F64CpuSseKernel,
    Atan2F64CpuAvx2Kernel,
    Atan2F64CpuAvx512Kernel
);
