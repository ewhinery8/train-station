//! Compute kernels, one file per dtype family.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod across_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod column_across_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod column_avx2;
pub(super) mod complex;
pub(super) mod cpu;
pub(super) mod cpu_team;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod direct_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod direct_avx512;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod drive_avx2;
pub(super) mod f64;
pub(super) mod gemm;
pub(super) mod half;
pub(super) mod int;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod lanes_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod live_avx2;
pub(super) mod microkernel;
pub(super) mod pack;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod packed_avx2;
pub(super) mod simd;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod tile_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod transpose_avx2;
pub(super) mod transposed;
