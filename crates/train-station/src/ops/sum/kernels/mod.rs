//! Compute kernels, one file per dtype family.

pub(super) mod complex;
pub(super) mod cpu;
pub(super) mod dtype_arithmetic;
pub(super) mod dtype_cpu;
pub(super) mod dtype_load;
pub(crate) mod dtyped;
pub(super) mod f64;
pub(crate) mod f64_native;
pub(super) mod simd;
