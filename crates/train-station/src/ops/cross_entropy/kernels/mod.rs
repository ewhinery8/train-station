//! Compute kernels, one file per dtype family.

pub(super) mod cpu;
pub(super) mod half_staging;
pub(super) mod typed;
pub(super) mod typed_float;
pub(super) mod typed_row;
mod typed_vector;
