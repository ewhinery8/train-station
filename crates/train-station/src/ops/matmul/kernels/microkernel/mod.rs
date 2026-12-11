//! Register microkernels for packed F32 GEMM.
//!
//! AVX2+FMA 6×16 (12 ymm acc + 2 B + 1 broadcast = 15). AVX-512 14×32 and 6×64
//! keep the full Mr×Nr tile in registers across Kc. Contiguous-N edges use
//! AVX2 maskload/maskstore or AVX-512 k-masks. SSE is labeled scalar: same
//! ascending-K `mul_add` chain. Logical `kc` only — never FMA padded K.

use super::pack::LiveMatrix;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::matmul::column::ColumnRows;
use crate::ops::matmul::whole::Step;
use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::simd::{CpuFeatures, Isa};

/// Microkernel arguments over packed A/B and live C, for elements of type `T`.
pub(crate) struct MicroPanel<T> {
    pub(crate) epilogue: *const crate::ops::matmul::epilogue::Epilogue,
    pub(crate) finish_nan: bool,
    pub packed_a: *const T,
    pub packed_b: *const T,
    /// Elements between successive K columns in packed A (Mc or Mr).
    pub a_stride: usize,
    /// Elements between successive K rows in packed B (Nc or Nr).
    pub b_stride: usize,
    pub out: *mut u8,
    pub c_row: isize,
    pub c_col: isize,
    pub c_base: usize,
    pub row0: usize,
    pub col0: usize,
    pub mr: usize,
    pub nr: usize,
    pub kc: usize,
    pub load_c: bool,
}

impl<T> Clone for MicroPanel<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for MicroPanel<T> {}

/// F32 microkernel arguments.
pub(in crate::ops::matmul) type Micro = MicroPanel<f32>;

/// A float the packed GEMM driver computes in: its width and its register microkernels.
pub(crate) trait GemmElement: CanonicalFloat + Send + Sync + 'static {
    /// Bytes per element.
    const BYTES: usize;
    /// `-0.0`: the value a sum is unchanged by, signed zeros included.
    const IDENTITY: Self;
    #[inline(always)]
    fn finish(self) -> Self {
        self
    }

    /// One fused multiply-add rounding: `self * factor + accumulator`.
    fn mul_add(self, factor: Self, accumulator: Self) -> Self;
    /// The microkernel chosen once per call.
    type Path: Copy + Send + Sync;
    fn select(isa: Isa, features: CpuFeatures, tile: (usize, usize)) -> Self::Path;
    /// # Safety
    /// Packed A/B cover `mr×kc` and `kc×nr` initialized elements; C spans are exclusive.
    unsafe fn packed(path: Self::Path, panel: MicroPanel<Self>);
    /// # Safety
    /// Live operands span the panel's logical `mr×kc` and `kc×nr`; C is exclusive.
    unsafe fn direct(path: Self::Path, matrices: [LiveMatrix; 2], panel: MicroPanel<Self>);
    /// Runs `step` with this path's whole-product driver and reports whether it did.
    ///
    /// A path without one declines every step and the per-tile drivers run it.
    ///
    /// # Safety
    /// The step's run names operands that span its matrix, packs sized for its schedule and
    /// output elements nothing else touches while the step runs.
    #[inline]
    unsafe fn whole(path: Self::Path, step: Step<'_, Self>) -> bool {
        let _ = (path, step);
        false
    }

    /// Tree sums of `count` one-column outputs with this element's vector leaf.
    ///
    /// # Safety
    /// AVX2 and FMA3 are present. The run's operands hold its terms at its strides, and
    /// `sums` has room for `count` elements nothing else touches.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn column(run: &ColumnRows<Self>, sums: *mut Self, count: usize);

    /// Publishes the one output of a single-element panel.
    ///
    /// # Safety
    /// The panel names one output element nothing else touches.
    #[inline]
    unsafe fn store_one(panel: MicroPanel<Self>, value: Self) {
        let value = if panel.finish_nan {
            value.finish()
        } else {
            value
        };
        let offset = panel.c_base.wrapping_add_signed(
            (panel.row0 as isize).wrapping_mul(panel.c_row)
                + (panel.col0 as isize).wrapping_mul(panel.c_col),
        );

        // SAFETY: the caller proved the element.
        unsafe { panel.out.wrapping_add(offset).cast::<Self>().write(value) };
    }
}

impl GemmElement for f32 {
    const BYTES: usize = 4;
    const IDENTITY: Self = -0.0;
    #[inline(always)]
    fn mul_add(self, factor: f32, accumulator: f32) -> f32 {
        f32::mul_add(self, factor, accumulator)
    }

    #[inline(always)]
    fn finish(self) -> Self {
        crate::ops::matmul::finish::scalar(self)
    }

    type Path = MicroPath;
    #[inline]
    fn select(isa: Isa, features: CpuFeatures, tile: (usize, usize)) -> MicroPath {
        MicroPath::select(isa, features, tile)
    }

    /// # Safety
    /// The `GemmElement::packed` contract: packed A/B cover `mr×kc` and `kc×nr` initialized
    /// elements and C spans are exclusive.
    #[inline]
    unsafe fn packed(path: MicroPath, panel: Micro) {
        // SAFETY: the caller's contract is `MicroPath::packed`'s.
        unsafe { path.packed(panel) }
    }

    /// # Safety
    /// The `GemmElement::direct` contract: live operands span the panel's logical `mr×kc` and
    /// `kc×nr` extents and C is exclusive.
    #[inline]
    unsafe fn direct(path: MicroPath, matrices: [LiveMatrix; 2], panel: Micro) {
        // SAFETY: the caller's contract is `MicroPath::direct`'s.
        unsafe { path.direct(matrices, panel) }
    }

    /// # Safety
    /// The `GemmElement::whole` contract.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    unsafe fn whole(path: MicroPath, step: Step<'_, f32>) -> bool {
        // SAFETY: `select` proved AVX2 and FMA3 for this variant; the caller proves the run.
        path == MicroPath::Avx2Tile6x16 && unsafe { super::drive_avx2::step(step) }
    }

    /// # Safety
    /// The `GemmElement::column` contract.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    unsafe fn column(run: &ColumnRows<f32>, sums: *mut f32, count: usize) {
        // SAFETY: the caller's contract is `vector_rows`'s.
        unsafe { crate::ops::matmul::column::vector_rows(run, sums, count) }
    }

    /// # Safety
    /// The `GemmElement::store_one` contract.
    #[inline]
    unsafe fn store_one(panel: Micro, value: f32) {
        // SAFETY: the caller proved the panel's one element.
        unsafe { crate::ops::matmul::epilogue::scalar_store(panel, (0, 0), value) }
    }
}

/// Microkernel selected once per call from the schedule and effective runtime features.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum MicroPath {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2Tile6x16,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512Tile14x32,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512Tile6x64,
    /// Ascending-K chain compiled with `fma` so LLVM emits `vfmadd*ss`, not `fmaf`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    ScalarFma,
    Scalar,
}

impl MicroPath {
    pub(crate) fn select(isa: Isa, features: CpuFeatures, tile: (usize, usize)) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let (mr, nr) = tile;
            let avx512 = features.avx512f() && features.fma();

            match isa {
                Isa::Avx2 if features.avx2() && features.fma() => Self::Avx2Tile6x16,
                Isa::Avx512 if avx512 && mr == 6 && nr == 64 => Self::Avx512Tile6x64,
                Isa::Avx512 if avx512 => Self::Avx512Tile14x32,
                _ if features.fma() => Self::ScalarFma,
                _ => Self::Scalar,
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = (isa, features, tile);
            Self::Scalar
        }
    }

    /// # Safety
    /// Packed A/B cover `mr×kc` and `kc×nr` initialized f32s; C spans are exclusive.
    #[inline]
    pub(crate) unsafe fn packed(self, panel: Micro) {
        // SAFETY: `select` proved each variant's host features; caller proves spans.
        unsafe {
            match self {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::Avx2Tile6x16 => x86::avx2_6x16(panel),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::Avx512Tile14x32 => x86::avx512_14x32(panel),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::Avx512Tile6x64 => x86::avx512_6x64(panel),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::ScalarFma => scalar_micro_fma(panel),
                _ => scalar_micro_soft(panel),
            }
        }
    }

    /// Direct (unpacked) ascending-K panel for small / GEMV paths.
    ///
    /// # Safety
    /// `left.base`/`right.base` already include the panel's (row0,k0)/(k0,col0)
    /// origins for this tile; strides reach `kc` terms; C is exclusive.
    #[inline]
    pub(in crate::ops::matmul) unsafe fn direct(
        self,
        [left, right]: [LiveMatrix; 2],
        panel: Micro,
    ) {
        // SAFETY: every variant except `Scalar` was selected with FMA3 present.
        unsafe {
            match self {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::Avx2Tile6x16 => super::direct_avx2::avx2_direct(left, right, panel),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::Avx512Tile14x32 | Self::Avx512Tile6x64 => {
                    super::direct_avx512::avx512_direct(left, right, panel)
                }
                Self::Scalar => direct_scalar_soft(left, right, panel),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Self::ScalarFma => direct_scalar_fma(left, right, panel),
            }
        }
    }
}

macro_rules! scalar_chain {
    ($panel:ident) => {{
        for row in 0..$panel.mr {
            for col in 0..$panel.nr {
                let out = c_ptr($panel, row, col);
                let mut acc = if $panel.load_c {
                    // SAFETY: prior Kc panel wrote this C element.
                    unsafe { out.read() }
                } else {
                    0.0f32
                };

                for k in 0..$panel.kc {
                    // SAFETY: packed panels hold exactly logical kc terms.
                    unsafe {
                        let left = $panel.packed_a.add(k * $panel.a_stride + row).read();
                        let right = $panel.packed_b.add(k * $panel.b_stride + col).read();
                        acc = left.mul_add(right, acc);
                    }
                }

                // SAFETY: exclusive dest.
                unsafe { crate::ops::matmul::epilogue::scalar_store($panel, (row, col), acc) };
            }
        }
    }};
}

/// Ascending-K scalar chain; also the strided-C fallback inside the vector tiles.
///
/// # Safety
/// FMA3 present; spans as for [`MicroPath::packed`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
pub(in crate::ops::matmul) unsafe fn scalar_micro_fma(panel: Micro) {
    scalar_chain!(panel);
}

/// Soft ascending-K chain when FMA3 is unavailable.
///
/// # Safety
/// Same as [`MicroPath::packed`].
unsafe fn scalar_micro_soft(panel: Micro) {
    scalar_chain!(panel);
}

#[inline]
pub(in crate::ops::matmul) fn c_ptr(panel: Micro, row: usize, col: usize) -> *mut f32 {
    let offset = panel.c_base.wrapping_add_signed(
        (panel.row0 as isize + row as isize).wrapping_mul(panel.c_row)
            + (panel.col0 as isize + col as isize).wrapping_mul(panel.c_col),
    );
    panel.out.wrapping_add(offset).cast()
}

macro_rules! direct_chain {
    ($left:ident, $right:ident, $panel:ident) => {{
        for row in 0..$panel.mr {
            for col in 0..$panel.nr {
                let out = c_ptr($panel, row, col);
                let mut acc = if $panel.load_c {
                    // SAFETY: prior Kc panel wrote this C element.
                    unsafe { out.read() }
                } else {
                    0.0f32
                };
                let a_row = $left
                    .base
                    .wrapping_offset((row as isize).wrapping_mul($left.row_stride));
                let b_col = $right
                    .base
                    .wrapping_offset((col as isize).wrapping_mul($right.col_stride));

                for k in 0..$panel.kc {
                    // SAFETY: live layouts span logical kc for this tile.
                    unsafe {
                        let left_val = a_row
                            .wrapping_offset((k as isize).wrapping_mul($left.col_stride))
                            .cast::<f32>()
                            .read();
                        let right_val = b_col
                            .wrapping_offset((k as isize).wrapping_mul($right.row_stride))
                            .cast::<f32>()
                            .read();
                        acc = left_val.mul_add(right_val, acc);
                    }
                }

                // SAFETY: exclusive dest.
                unsafe { crate::ops::matmul::epilogue::scalar_store($panel, (row, col), acc) };
            }
        }
    }};
}

/// # Safety
/// FMA3 present; spans as for [`MicroPath::direct`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn direct_scalar_fma(left: LiveMatrix, right: LiveMatrix, panel: Micro) {
    direct_chain!(left, right, panel);
}

/// # Safety
/// Same as [`MicroPath::direct`].
unsafe fn direct_scalar_soft(left: LiveMatrix, right: LiveMatrix, panel: Micro) {
    direct_chain!(left, right, panel);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    pub(crate) use crate::ops::matmul::kernels::microkernel::avx2::avx2_6x16;
    pub(crate) use crate::ops::matmul::kernels::microkernel::avx512::{avx512_6x64, avx512_14x32};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(in crate::ops::matmul) mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(in crate::ops::matmul) mod avx512;
pub(in crate::ops::matmul) mod double;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(in crate::ops::matmul) mod f64_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(in crate::ops::matmul) mod f64_avx512;
#[cfg(test)]
mod tests;
