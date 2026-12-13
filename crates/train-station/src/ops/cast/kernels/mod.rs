//! Compute kernels, one file per dtype family.

pub(super) mod cpu;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod half_simd;
pub(super) mod numeric;
pub(super) mod numeric_kernel;
pub(super) mod numeric_simd;
pub(super) mod table;
