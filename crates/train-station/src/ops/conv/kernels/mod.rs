//! Compute kernels, one file per dtype family.

pub(super) mod complex;
pub(super) mod cpu;
pub(super) mod gemm;
pub(super) mod int;
pub(super) mod pack;
mod panels;
pub(super) mod typed;
pub(super) mod typed_configuration;
