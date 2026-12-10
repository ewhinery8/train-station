//! AVX2+FMA F64 register tiles: 6 rows × 8 columns (12 accumulators + 2 B + 1 broadcast = 15
//! registers). Every shape up to 6×8, partial tiles and live strides included, is one
//! monomorphized tile, so edges keep their accumulators in registers too.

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
/// AVX2+FMA3. Packed A/B cover `mr×kc` and `kc×nr` initialized f64 with `mr ≤ 6`,
/// `nr ≤ 8`; C is exclusive. Logical `kc` only.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn avx2_f64_packed(panel: MicroF64) {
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
/// AVX2+FMA3. `left`/`right` span the panel's logical `mr×kc` and `kc×nr`; C is exclusive.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn avx2_f64_direct(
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
/// As for [`avx2_f64_packed`].
#[target_feature(enable = "avx2,fma")]
unsafe fn tile(panel: MicroF64, operands: Operands) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }
    let full = panel.nr.is_multiple_of(4);
    let vectors = panel.nr.div_ceil(4);
    macro_rules! pick_avx2_tile {
        ($($rows:literal),+) => {
            // SAFETY: rows and columns are inside the 6×8 register tile.
            unsafe {
                match (panel.mr, vectors, full) {
                    $(
                        ($rows, 1, true) => run::<$rows, 1, true>(panel, operands),
                        ($rows, 1, false) => run::<$rows, 1, false>(panel, operands),
                        ($rows, 2, true) => run::<$rows, 2, true>(panel, operands),
                        ($rows, 2, false) => run::<$rows, 2, false>(panel, operands),
                    )+
                    _ => unreachable!("avx2 f64 tile is at most 6 rows by 8 columns"),
                }
            }
        };
    }
    pick_avx2_tile!(1, 2, 3, 4, 5, 6);
}

/// Lane mask of the first `lanes` of four 64-bit lanes.
#[target_feature(enable = "avx2,fma")]
fn lane_mask(lanes: usize) -> arch::__m256i {
    let lane = |index: usize| if lanes > index { -1i64 } else { 0 };
    arch::_mm256_set_epi64x(lane(3), lane(2), lane(1), lane(0))
}

/// `MR` rows by `4 * NV` columns, `FULL` when the last vector has four live columns.
///
/// # Safety
/// As for [`avx2_f64_packed`], with `mr == MR` and `nr` in the vector range.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::min_ident_chars)]
unsafe fn run<const MR: usize, const NV: usize, const FULL: bool>(
    panel: MicroF64,
    operands: Operands,
) {
    let tail = panel.nr - 4 * (NV - 1);
    let tail_mask = lane_mask(tail);
    // SAFETY: every access below is inside the proven operand and C spans.
    unsafe {
        let mut acc = [[arch::_mm256_setzero_pd(); NV]; MR];
        if panel.load_c {
            for (row, line) in acc.iter_mut().enumerate() {
                for (vector, slot) in line.iter_mut().enumerate() {
                    *slot = load_c(panel, (row, vector), lanes_of::<NV, FULL>(vector, tail));
                }
            }
        }
        let mut a_k = 0isize;
        let mut b_k = 0isize;
        for _ in 0..panel.kc {
            let mut b = [arch::_mm256_setzero_pd(); NV];
            for (vector, slot) in b.iter_mut().enumerate() {
                let lanes = lanes_of::<NV, FULL>(vector, tail);
                *slot = load_b(operands, b_k, (vector, lanes), tail_mask);
            }
            for (row, line) in acc.iter_mut().enumerate() {
                let address = operands.a.offset(
                    (row as isize)
                        .wrapping_mul(operands.a_row)
                        .wrapping_add(a_k),
                );
                let a = arch::_mm256_broadcast_sd(&*address.cast::<f64>());
                for (vector, slot) in line.iter_mut().enumerate() {
                    *slot = arch::_mm256_fmadd_pd(a, b[vector], *slot);
                }
            }
            a_k = a_k.wrapping_add(operands.a_k);
            b_k = b_k.wrapping_add(operands.b_k);
        }
        for (row, line) in acc.iter().enumerate() {
            for (vector, slot) in line.iter().enumerate() {
                store_c(
                    panel,
                    (row, vector),
                    lanes_of::<NV, FULL>(vector, tail),
                    *slot,
                );
            }
        }
    }
}

/// Live lanes of column vector `vector`: four, except the last vector of a partial tile.
#[inline(always)]
const fn lanes_of<const NV: usize, const FULL: bool>(vector: usize, tail: usize) -> usize {
    if vector + 1 == NV && !FULL { tail } else { 4 }
}

/// Column vector of B at K offset `b_k`: contiguous lanes load; strided columns gather.
///
/// # Safety
/// The addressed `lanes` elements are initialized; AVX2.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn load_b(
    operands: Operands,
    b_k: isize,
    column: (usize, usize),
    mask: arch::__m256i,
) -> arch::__m256d {
    let (vector, lanes) = column;
    let first = operands
        .b
        .wrapping_offset(b_k.wrapping_add((4 * vector) as isize * operands.b_n));
    // SAFETY: the caller proves the lanes.
    unsafe {
        if operands.b_n == 8 {
            if lanes == 4 {
                arch::_mm256_loadu_pd(first.cast())
            } else {
                arch::_mm256_maskload_pd(first.cast(), mask)
            }
        } else {
            let mut gathered = [0.0f64; 4];
            for (lane, slot) in gathered.iter_mut().enumerate().take(lanes) {
                *slot = first
                    .offset((lane as isize).wrapping_mul(operands.b_n))
                    .cast::<f64>()
                    .read_unaligned();
            }
            arch::_mm256_loadu_pd(gathered.as_ptr())
        }
    }
}

/// C vector at `(row, vector)` of the tile.
///
/// # Safety
/// The addressed `lanes` elements were written by the prior K panel; AVX2.
#[target_feature(enable = "avx2,fma")]
unsafe fn load_c(panel: MicroF64, at: (usize, usize), lanes: usize) -> arch::__m256d {
    let (row, vector) = at;
    // SAFETY: the caller proves the lanes.
    unsafe {
        if panel.c_col == 8 {
            let first = c_ptr_f64(panel, row, 4 * vector);
            if lanes == 4 {
                arch::_mm256_loadu_pd(first)
            } else {
                arch::_mm256_maskload_pd(first, lane_mask(lanes))
            }
        } else {
            let mut gathered = [0.0f64; 4];
            for (lane, slot) in gathered.iter_mut().enumerate().take(lanes) {
                *slot = c_ptr_f64(panel, row, 4 * vector + lane).read();
            }
            arch::_mm256_loadu_pd(gathered.as_ptr())
        }
    }
}

/// Store the C vector at `(row, vector)` of the tile.
///
/// # Safety
/// The addressed `lanes` elements are exclusive; AVX2.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn store_c(panel: MicroF64, at: (usize, usize), lanes: usize, value: arch::__m256d) {
    let (row, vector) = at;
    // SAFETY: the caller proves the lanes.
    unsafe {
        if panel.c_col == 8 {
            let first = c_ptr_f64(panel, row, 4 * vector);
            if lanes == 4 {
                arch::_mm256_storeu_pd(first, value);
            } else {
                arch::_mm256_maskstore_pd(first, lane_mask(lanes), value);
            }
        } else {
            let mut scattered = [0.0f64; 4];
            arch::_mm256_storeu_pd(scattered.as_mut_ptr(), value);
            for (lane, element) in scattered.iter().enumerate().take(lanes) {
                c_ptr_f64(panel, row, 4 * vector + lane).write(*element);
            }
        }
    }
}
