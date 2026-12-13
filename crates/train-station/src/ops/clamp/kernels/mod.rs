//! Compute kernels, one file per dtype family.

pub(super) mod cpu;
pub(super) mod int;
#[cfg(target_arch = "x86_64")]
pub(super) mod int_lanes;
