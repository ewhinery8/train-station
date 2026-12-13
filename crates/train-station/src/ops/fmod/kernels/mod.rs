//! Compute kernels, one file per dtype family.

pub(super) mod cpu;
pub(super) mod f64;
pub(super) mod half;
pub(super) mod int;
pub(super) mod simd;
pub(super) mod simd_f64;
