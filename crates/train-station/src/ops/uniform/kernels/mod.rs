//! Compute kernels, one file per dtype family.

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;
pub(crate) mod complex;
pub(crate) mod lanes;
pub(crate) mod typed;
