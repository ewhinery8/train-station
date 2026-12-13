//! Shared typed inference and CPU walkers. Not an operation catalog.

pub(crate) const INLINE_RANK: usize = 8;

pub(crate) mod attr_unary;
pub(crate) mod axis_rows;
pub(crate) mod bodies;
pub(crate) mod broadcast;
pub(crate) mod canonical;
pub(crate) mod column_walk;
pub(crate) mod complex;
pub(crate) mod construction;
pub(crate) mod copy_tiles;
pub(crate) mod cpu;
pub(crate) mod cpu_run;
pub(crate) mod detached_operation;
pub(crate) mod drivers;
pub(crate) mod fusion_tiles;
pub(crate) mod gather_rows;
pub(crate) mod half_reduce;
pub(crate) mod index_lines;
pub(crate) mod lane_ops;
pub(crate) mod lanes;
#[cfg(feature = "validation")]
pub(crate) mod native_pack;
pub(crate) mod normalization;
pub(crate) mod online_statistics;
pub(crate) mod operators;
pub(crate) mod original_scalar;
pub(crate) mod packed_line;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod packed_nan;
pub(in crate::ops) mod pair_lanes;
pub(crate) mod pair_vjp;
pub(crate) mod predicate;
pub(crate) mod random;
mod rank_slots;
pub(crate) mod reduced_index;
pub(crate) mod reduction;
pub(crate) mod row_walk;
pub(crate) mod scan;
pub(crate) mod simd;
pub(crate) mod small;
pub(crate) mod span;
pub(crate) mod span_walk;
pub(crate) mod wide_class;
pub(crate) mod zero_adjoint;

/// The x86 intrinsics module of the compilation target, named once for every kernel file.
#[cfg(target_arch = "x86")]
pub(crate) use std::arch::x86 as arch;
/// The x86 intrinsics module of the compilation target, named once for every kernel file.
#[cfg(target_arch = "x86_64")]
pub(crate) use std::arch::x86_64 as arch;

pub(crate) mod adjoint;
pub(crate) mod int;
pub(crate) mod math;
pub(crate) mod scatter;
pub(crate) mod sum;
#[cfg(test)]
pub(crate) mod tests;
pub(crate) mod unary;
