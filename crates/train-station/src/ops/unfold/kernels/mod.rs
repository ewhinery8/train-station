//! Compute kernels, one file per dtype family.

#[cfg(target_arch = "x86_64")]
pub(super) mod rows_x86;
