//! Compute kernels, one file per dtype family.

pub(super) mod cpu;
pub(crate) mod f32_reverse;
pub(crate) mod wide;
