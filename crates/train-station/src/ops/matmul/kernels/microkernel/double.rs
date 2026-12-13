//! F64 register microkernels for packed GEMM: AVX2+FMA 6×8, AVX-512 14×16 and the
//! ascending-K scalar chain. Every path computes one `fma` chain per output from `+0`
//! (or the C value of the previous K panel) over logical `kc` only, so scalar, SSE2, AVX2
//! and AVX-512 give the same bits.

use super::{GemmElement, MicroPanel};
use crate::ops::matmul::kernels::pack::LiveMatrix;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::matmul::whole::Step;
use crate::ops::shared::simd::{CpuFeatures, Isa};

/// F64 microkernel arguments.
pub(in crate::ops::matmul) type MicroF64 = MicroPanel<f64>;

/// The F64 microkernel selected once per call from the schedule and effective runtime features.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum MicroPathF64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2Tile6x8,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512Tile14x16,
    /// Ascending-K chain compiled with `fma` so LLVM emits `vfmadd*sd`, not `fma`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    ScalarFma,
    Scalar,
}

impl MicroPathF64 {
    fn choose(isa: Isa, features: CpuFeatures) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match isa {
                Isa::Avx2 if features.avx2() && features.fma() => Self::Avx2Tile6x8,
                Isa::Avx512 if features.avx512f() && features.fma() => Self::Avx512Tile14x16,
                _ if features.fma() => Self::ScalarFma,
                _ => Self::Scalar,
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = (isa, features);
            Self::Scalar
        }
    }
}

impl GemmElement for f64 {
    const BYTES: usize = 8;
    const IDENTITY: Self = -0.0;
    type Path = MicroPathF64;

    #[inline(always)]
    fn mul_add(self, factor: f64, accumulator: f64) -> f64 {
        f64::mul_add(self, factor, accumulator)
    }

    #[inline]
    fn select(isa: Isa, features: CpuFeatures, _tile: (usize, usize)) -> MicroPathF64 {
        MicroPathF64::choose(isa, features)
    }

    /// # Safety
    /// The `GemmElement::packed` contract: packed A/B cover `mr×kc` and `kc×nr` initialized
    /// elements and C spans are exclusive.
    #[inline]
    unsafe fn packed(path: MicroPathF64, panel: MicroF64) {
        // SAFETY: `choose` proved each variant's host features; the caller proves spans.
        unsafe {
            match path {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                MicroPathF64::Avx2Tile6x8 => super::f64_avx2::avx2_f64_packed(panel),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                MicroPathF64::Avx512Tile14x16 => super::f64_avx512::avx512_f64_packed(panel),

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                MicroPathF64::ScalarFma => scalar_packed_fma(panel),
                _ => scalar_packed(panel),
            }
        }
    }

    /// # Safety
    /// The `GemmElement::direct` contract: live operands span the panel's logical `mr×kc` and
    /// `kc×nr` extents and C is exclusive.
    #[inline]
    unsafe fn direct(path: MicroPathF64, matrices: [LiveMatrix; 2], panel: MicroF64) {
        let [left, right] = matrices;

        // SAFETY: as for `packed`; live operands span the panel's logical extent.
        unsafe {
            match path {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                MicroPathF64::Avx2Tile6x8 => super::f64_avx2::avx2_f64_direct(left, right, panel),

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                MicroPathF64::Avx512Tile14x16 => {
                    super::f64_avx512::avx512_f64_direct(left, right, panel)
                }

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                MicroPathF64::ScalarFma => scalar_direct_fma(left, right, panel),
                _ => scalar_direct(left, right, panel),
            }
        }
    }

    /// # Safety
    /// The `GemmElement::whole` contract.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    unsafe fn whole(path: MicroPathF64, step: Step<'_, f64>) -> bool {
        // SAFETY: `choose` proved AVX2 and FMA3 for this variant; the caller proves the run.
        path == MicroPathF64::Avx2Tile6x8
            && unsafe { crate::ops::matmul::kernels::drive_avx2::step(step) }
    }

    /// # Safety
    /// The `GemmElement::column` contract.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    unsafe fn column(
        run: &crate::ops::matmul::column::ColumnRows<f64>,
        sums: *mut f64,
        count: usize,
    ) {
        // SAFETY: the caller's contract is `vector_rows`'s.
        unsafe { crate::ops::matmul::column::vector_rows(run, sums, count) }
    }
}

/// Address of C element `(row, col)` of the panel.
#[inline]
pub(in crate::ops::matmul) fn c_ptr_f64(panel: MicroF64, row: usize, col: usize) -> *mut f64 {
    let offset = panel.c_base.wrapping_add_signed(
        (panel.row0 as isize + row as isize).wrapping_mul(panel.c_row)
            + (panel.col0 as isize + col as isize).wrapping_mul(panel.c_col),
    );
    panel.out.wrapping_add(offset).cast()
}

/// Ascending-K scalar chain over a packed panel.
///
/// # Safety
/// Packed A/B cover `mr×kc` and `kc×nr` initialized f64; C spans are exclusive.
#[inline(always)]
unsafe fn scalar_chain(panel: MicroF64) {
    for row in 0..panel.mr {
        for col in 0..panel.nr {
            let out = c_ptr_f64(panel, row, col);
            let mut acc = if panel.load_c {
                // SAFETY: the prior K panel wrote this C element.
                unsafe { out.read() }
            } else {
                0.0f64
            };

            for k in 0..panel.kc {
                // SAFETY: packed panels hold exactly logical kc terms.
                unsafe {
                    let left = panel.packed_a.add(k * panel.a_stride + row).read();
                    let right = panel.packed_b.add(k * panel.b_stride + col).read();
                    acc = left.mul_add(right, acc);
                }
            }

            // SAFETY: exclusive destination.
            unsafe { out.write(acc) };
        }
    }
}

/// Ascending-K scalar chain over live strided operands.
///
/// # Safety
/// Live layouts span logical `kc` for the tile; C is exclusive.
#[inline(always)]
unsafe fn direct_chain(left: LiveMatrix, right: LiveMatrix, panel: MicroF64) {
    for row in 0..panel.mr {
        for col in 0..panel.nr {
            let out = c_ptr_f64(panel, row, col);
            let mut acc = if panel.load_c {
                // SAFETY: the prior K panel wrote this C element.
                unsafe { out.read() }
            } else {
                0.0f64
            };

            let a_row = left
                .base
                .wrapping_offset((row as isize).wrapping_mul(left.row_stride));
            let b_col = right
                .base
                .wrapping_offset((col as isize).wrapping_mul(right.col_stride));

            for k in 0..panel.kc {
                // SAFETY: live layouts span logical kc for this tile.
                unsafe {
                    let left_value = a_row
                        .wrapping_offset((k as isize).wrapping_mul(left.col_stride))
                        .cast::<f64>()
                        .read();
                    let right_value = b_col
                        .wrapping_offset((k as isize).wrapping_mul(right.row_stride))
                        .cast::<f64>()
                        .read();
                    acc = left_value.mul_add(right_value, acc);
                }
            }

            // SAFETY: exclusive destination.
            unsafe { out.write(acc) };
        }
    }
}

/// # Safety
/// FMA3 present; spans as for [`GemmElement::packed`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn scalar_packed_fma(panel: MicroF64) {
    // SAFETY: the caller proves the spans.
    unsafe { scalar_chain(panel) }
}

/// Soft chain when FMA3 is unavailable.
///
/// # Safety
/// Spans as for [`GemmElement::packed`].
unsafe fn scalar_packed(panel: MicroF64) {
    // SAFETY: the caller proves the spans.
    unsafe { scalar_chain(panel) }
}

/// # Safety
/// FMA3 present; spans as for [`GemmElement::direct`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn scalar_direct_fma(left: LiveMatrix, right: LiveMatrix, panel: MicroF64) {
    // SAFETY: the caller proves the spans.
    unsafe { direct_chain(left, right, panel) }
}

/// # Safety
/// Spans as for [`GemmElement::direct`].
unsafe fn scalar_direct(left: LiveMatrix, right: LiveMatrix, panel: MicroF64) {
    // SAFETY: the caller proves the spans.
    unsafe { direct_chain(left, right, panel) }
}
