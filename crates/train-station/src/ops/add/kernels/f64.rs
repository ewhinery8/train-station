//! F64 kernels for `add`: the F32 body on F64 registers, one kernel per ISA.

use super::cpu::AddBody;
use crate::ops::add::ADD;

crate::elementwise_kernels!(
    binary_f64,
    AddBody,
    ADD,
    "add_f64",
    AddF64CpuScalarKernel,
    AddF64CpuSseKernel,
    AddF64CpuAvx2Kernel,
    AddF64CpuAvx512Kernel
);
