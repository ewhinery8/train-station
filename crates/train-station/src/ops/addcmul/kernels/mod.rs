//! Compute kernels, one file per dtype family.

pub(super) mod cpu;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod packed;
