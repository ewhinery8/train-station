//! Compute kernels, one file per dtype family.

pub(super) mod integer;
#[cfg(target_arch = "x86_64")]
pub(super) mod integer_compare;
pub(super) mod integer_lanes;
pub(super) mod lanes;
