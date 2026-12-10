//! AVX-512F F64 register tiles: 14 rows × 16 columns (28 accumulators + 2 B + 1 broadcast =
//! 31 of 32 registers). Compiled on every x86 build; executed only where the host has
//! AVX-512F with FMA (hardware-validation backlog).
//!
//! Every shape up to 14×16, partial tiles and live strides included, is one monomorphized
//! tile; column tails use `k`-masked loads and stores, so no lane outside the tile is read.

use super::double::{MicroF64, c_ptr_f64};
use crate::ops::matmul::kernels::pack::LiveMatrix;

use crate::ops::shared::arch;

/// A and B as byte-addressed matrices: element `(row, k)` of A at `a + row * a_row + k * a_k`,
/// element `(k, col)` of B at `b + k * b_k + col * b_n`.
#[derive(Clone, Copy)]
#[allow(clippy::min_ident_chars)]
struct Operands {
    a: *const u8,
    a_row: isize,
    a_k: isize,
    b: *const u8,
    b_k: isize,
    b_n: isize,
}

/// Packed panels: A is `mr`-adjacent rows per K step, B is `nr`-adjacent columns.
///
/// # Safety
/// AVX-512F. Packed A/B cover `mr×kc` and `kc×nr` initialized f64 with `mr ≤ 14`,
/// `nr ≤ 16`; C is exclusive. Logical `kc` only.
#[target_feature(enable = "avx512f")]
pub(in crate::ops::matmul) unsafe fn avx512_f64_packed(panel: MicroF64) {
    let operands = Operands {
        a: panel.packed_a.cast(),
        a_row: 8,
        a_k: (panel.a_stride as isize).wrapping_mul(8),
        b: panel.packed_b.cast(),
        b_k: (panel.b_stride as isize).wrapping_mul(8),
        b_n: 8,
    };

    // SAFETY: the caller proves the spans.
    unsafe { tile(panel, operands) }
}

/// Live-stride operands: the same chain on the stored byte strides.
///
/// # Safety
/// AVX-512F. `left`/`right` span the panel's logical `mr×kc` and `kc×nr`; C is exclusive.
#[target_feature(enable = "avx512f")]
pub(in crate::ops::matmul) unsafe fn avx512_f64_direct(
    left: LiveMatrix,
    right: LiveMatrix,
    panel: MicroF64,
) {
    let operands = Operands {
        a: left.base,
        a_row: left.row_stride,
        a_k: left.col_stride,
        b: right.base,
        b_k: right.row_stride,
        b_n: right.col_stride,
    };

    // SAFETY: the caller proves the spans.
    unsafe { tile(panel, operands) }
}

/// Pick the monomorphized tile for the panel's rows and column vectors.
///
/// # Safety
/// As for [`avx512_f64_packed`].
#[target_feature(enable = "avx512f")]
unsafe fn tile(panel: MicroF64, operands: Operands) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }

    let vectors = panel.nr.div_ceil(8);

    macro_rules! pick_avx512_tile {
        ($($rows:literal),+) => {
            // SAFETY: rows and columns are inside the 14×16 register tile.
            unsafe {
                match (panel.mr, vectors) {
                    $(
                        ($rows, 1) => run::<$rows, 1>(panel, operands),
                        ($rows, 2) => run::<$rows, 2>(panel, operands),
                    )+
                    _ => unreachable!("avx512 f64 tile is at most 14 rows by 16 columns"),
                }
            }
        };
    }

    pick_avx512_tile!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
}

/// `k`-mask of the first `lanes` of eight lanes.
#[inline(always)]
fn lane_mask(lanes: usize) -> arch::__mmask8 {
    (((1u16 << lanes) - 1) & 0xFF) as arch::__mmask8
}

/// Live lanes of column vector `vector` for `nr` columns: eight, except the last vector.
#[inline(always)]
fn lanes_of(vector: usize, nr: usize) -> usize {
    (nr - 8 * vector).min(8)
}

/// `MR` rows by `8 * NV` columns.
///
/// # Safety
/// As for [`avx512_f64_packed`], with `mr == MR` and `nr` in the vector range.
#[target_feature(enable = "avx512f")]
#[allow(clippy::min_ident_chars)]
unsafe fn run<const MR: usize, const NV: usize>(panel: MicroF64, operands: Operands) {
    // SAFETY: every access below is inside the proven operand and C spans.
    unsafe {
        let mut acc = [[arch::_mm512_setzero_pd(); NV]; MR];
        if panel.load_c {
            for (row, line) in acc.iter_mut().enumerate() {
                for (vector, slot) in line.iter_mut().enumerate() {
                    *slot = load_c(panel, (row, vector));
                }
            }
        }

        let mut a_k = 0isize;
        let mut b_k = 0isize;
        for _ in 0..panel.kc {
            let mut b = [arch::_mm512_setzero_pd(); NV];
            for (vector, slot) in b.iter_mut().enumerate() {
                *slot = load_b(operands, b_k, (vector, lanes_of(vector, panel.nr)));
            }

            for (row, line) in acc.iter_mut().enumerate() {
                let address = operands.a.offset(
                    (row as isize)
                        .wrapping_mul(operands.a_row)
                        .wrapping_add(a_k),
                );
                let a = arch::_mm512_set1_pd(address.cast::<f64>().read_unaligned());
                for (vector, slot) in line.iter_mut().enumerate() {
                    *slot = arch::_mm512_fmadd_pd(a, b[vector], *slot);
                }
            }

            a_k = a_k.wrapping_add(operands.a_k);
            b_k = b_k.wrapping_add(operands.b_k);
        }

        for (row, line) in acc.iter().enumerate() {
            for (vector, slot) in line.iter().enumerate() {
                store_c(panel, (row, vector), *slot);
            }
        }
    }
}

/// Column vector of B at K offset `b_k`: contiguous lanes load under a mask; strided
/// columns gather through a small array.
///
/// # Safety
/// The addressed `lanes` elements are initialized; AVX-512F.
#[target_feature(enable = "avx512f")]
unsafe fn load_b(operands: Operands, b_k: isize, column: (usize, usize)) -> arch::__m512d {
    let (vector, lanes) = column;
    let first = operands
        .b
        .wrapping_offset(b_k.wrapping_add((8 * vector) as isize * operands.b_n));

    // SAFETY: the caller proves the lanes.
    unsafe {
        if operands.b_n == 8 {
            arch::_mm512_maskz_loadu_pd(lane_mask(lanes), first.cast())
        } else {
            let mut gathered = [0.0f64; 8];
            for (lane, slot) in gathered.iter_mut().enumerate().take(lanes) {
                *slot = first
                    .offset((lane as isize).wrapping_mul(operands.b_n))
                    .cast::<f64>()
                    .read_unaligned();
            }
            arch::_mm512_loadu_pd(gathered.as_ptr())
        }
    }
}

/// C vector at `(row, vector)` of the tile.
///
/// # Safety
/// The addressed lanes were written by the prior K panel; AVX-512F.
#[target_feature(enable = "avx512f")]
unsafe fn load_c(panel: MicroF64, at: (usize, usize)) -> arch::__m512d {
    let (row, vector) = at;
    let lanes = lanes_of(vector, panel.nr);

    // SAFETY: the caller proves the lanes.
    unsafe {
        if panel.c_col == 8 {
            arch::_mm512_maskz_loadu_pd(lane_mask(lanes), c_ptr_f64(panel, row, 8 * vector))
        } else {
            let mut gathered = [0.0f64; 8];
            for (lane, slot) in gathered.iter_mut().enumerate().take(lanes) {
                *slot = c_ptr_f64(panel, row, 8 * vector + lane).read();
            }
            arch::_mm512_loadu_pd(gathered.as_ptr())
        }
    }
}

/// Store the C vector at `(row, vector)` of the tile.
///
/// # Safety
/// The addressed lanes are exclusive; AVX-512F.
#[target_feature(enable = "avx512f")]
unsafe fn store_c(panel: MicroF64, at: (usize, usize), value: arch::__m512d) {
    let (row, vector) = at;
    let lanes = lanes_of(vector, panel.nr);

    // SAFETY: the caller proves the lanes.
    unsafe {
        if panel.c_col == 8 {
            arch::_mm512_mask_storeu_pd(c_ptr_f64(panel, row, 8 * vector), lane_mask(lanes), value);
        } else {
            let mut scattered = [0.0f64; 8];
            arch::_mm512_storeu_pd(scattered.as_mut_ptr(), value);
            for (lane, element) in scattered.iter().enumerate().take(lanes) {
                c_ptr_f64(panel, row, 8 * vector + lane).write(*element);
            }
        }
    }
}
