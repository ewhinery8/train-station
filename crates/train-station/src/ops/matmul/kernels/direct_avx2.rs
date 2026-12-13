//! AVX2+FMA direct panel and GEMV. One ascending-K chain per output lane.

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    __m256, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_storeu_ps,
};

use super::microkernel::{Micro, c_ptr};
use super::pack::LiveMatrix;

/// Live-stride panel. N = 1 is the row-SIMD GEMV; wider N is an 8-wide panel.
///
/// # Safety
/// AVX2+FMA3. `left`/`right` span the panel's logical mr×kc and kc×nr.
/// C is exclusive.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_direct(left: LiveMatrix, right: LiveMatrix, panel: Micro) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }

    if panel.nr == 1 {
        // SAFETY: N = 1; one chain per row.
        unsafe { live_gemv(left, right, panel) };
        return;
    }

    let mut col = 0usize;
    while col < panel.nr {
        let lanes = (panel.nr - col).min(8);
        // SAFETY: this chunk's columns are inside nr.
        unsafe { live_chunk(left, right, panel, col, lanes) };
        col += 8;
    }
}

/// Packed N = 1: broadcast B, FMA across resident A rows.
///
/// # Safety
/// Packed A/B cover the logical panel. C is exclusive. AVX2+FMA3.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_gemv_packed(panel: Micro) {
    // SAFETY: packed pointers are the panel base.
    unsafe {
        live_gemv(
            LiveMatrix {
                base: panel.packed_a.cast(),
                row_stride: 4,
                col_stride: (panel.a_stride as isize).wrapping_mul(4),
            },
            LiveMatrix {
                base: panel.packed_b.cast(),
                row_stride: (panel.b_stride as isize).wrapping_mul(4),
                col_stride: 0,
            },
            panel,
        )
    }
}

/// Packed edge: one ascending-K chain per row, resident across K.
///
/// # Safety
/// AVX2+FMA3. Packed panels hold logical mr×kc and kc×nr. `c` may be strided.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_packed_rows(panel: Micro) {
    let mut col = 0usize;
    while col < panel.nr {
        let lanes = (panel.nr - col).min(8);
        // SAFETY: column chunk is inside the packed B panel.
        unsafe {
            packed_chunk(panel, col, lanes);
        }
        col += 8;
    }
}

/// # Safety
/// Spans as for [`avx2_direct`].
#[target_feature(enable = "avx2,fma")]
unsafe fn live_gemv(left: LiveMatrix, right: LiveMatrix, panel: Micro) {
    let mut row0 = 0usize;
    while row0 < panel.mr {
        let rows = (panel.mr - row0).min(6);
        // SAFETY: rows stay inside mr.
        unsafe { gemv_rows(left, right, panel, row0, rows) };
        row0 += 6;
    }
}

/// # Safety
/// `row0 + rows ≤ mr` and `rows ≤ 6`.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::min_ident_chars, clippy::too_many_arguments)]
unsafe fn gemv_rows(left: LiveMatrix, right: LiveMatrix, panel: Micro, row0: usize, rows: usize) {
    // SAFETY: exclusive C and logical K.
    unsafe {
        let mut acc = if panel.load_c {
            load_rows_c(panel, row0, rows)
        } else {
            _mm256_setzero_ps()
        };

        for k in 0..panel.kc {
            let b_addr = right
                .base
                .wrapping_offset((k as isize).wrapping_mul(right.row_stride));
            let b = _mm256_set1_ps(*b_addr.cast::<f32>());
            let a = row_values(left, row0, rows, k);
            acc = _mm256_fmadd_ps(a, b, acc);
        }

        store_rows(panel, row0, rows, acc);
    }
}

/// # Safety
/// Column `col` plus `lanes` stays inside the live N span.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::min_ident_chars, clippy::too_many_arguments)]
unsafe fn live_chunk(left: LiveMatrix, right: LiveMatrix, panel: Micro, col: usize, lanes: usize) {
    let rows = panel.mr.min(6);
    let mut acc = [_mm256_setzero_ps(); 6];

    // SAFETY: live A/B and exclusive C.
    unsafe {
        if panel.load_c {
            load_chunk_c(panel, col, lanes, rows, &mut acc);
        }

        for k in 0..panel.kc {
            let b_addr = right.base.wrapping_offset(
                (k as isize).wrapping_mul(right.row_stride)
                    + (col as isize).wrapping_mul(right.col_stride),
            );
            let b = b_lanes(b_addr, right.col_stride, lanes);
            fma_rows(left, k, rows, b, &mut acc);
        }

        store_chunk(panel, col, lanes, rows, &acc);
    }
}

/// # Safety
/// Packed B's k-slice contains `col + lanes` f32s. `lanes ≤ 8`.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::min_ident_chars)]
unsafe fn packed_chunk(panel: Micro, col: usize, lanes: usize) {
    let rows = panel.mr.min(6);
    let mut acc = [_mm256_setzero_ps(); 6];

    // SAFETY: packed panels and exclusive C.
    unsafe {
        if panel.load_c {
            load_chunk_c(panel, col, lanes, rows, &mut acc);
        }

        let mut left = panel.packed_a;
        let mut right = panel.packed_b.add(col);
        for _ in 0..panel.kc {
            let b = b_lanes(right.cast(), 4, lanes);
            fma_packed(left, rows, b, &mut acc);
            left = left.add(panel.a_stride);
            right = right.add(panel.b_stride);
        }

        store_chunk(panel, col, lanes, rows, &acc);
    }
}

/// # Safety
/// `rows ≤ 6` and `left` spans those rows at k.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::min_ident_chars,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]
unsafe fn fma_rows(left: LiveMatrix, k: usize, rows: usize, b: __m256, acc: &mut [__m256; 6]) {
    for row in 0..rows {
        let addr = left.base.wrapping_offset(
            (row as isize).wrapping_mul(left.row_stride)
                + (k as isize).wrapping_mul(left.col_stride),
        );
        // SAFETY: caller proved this A element.
        let a = _mm256_broadcast_ss(unsafe { &*addr.cast::<f32>() });
        acc[row] = _mm256_fmadd_ps(a, b, acc[row]);
    }
}

/// # Safety
/// `left` points at the first live row of this K and has `rows` contiguous f32s.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::min_ident_chars,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]
unsafe fn fma_packed(left: *const f32, rows: usize, b: __m256, acc: &mut [__m256; 6]) {
    for row in 0..rows {
        // SAFETY: micro-panel packs these rows contiguously.
        let a = _mm256_broadcast_ss(unsafe { &*left.add(row) });
        acc[row] = _mm256_fmadd_ps(a, b, acc[row]);
    }
}

/// Broadcast of up to 6 live A rows at this K. Inactive lanes stay zero.
///
/// # Safety
/// The `rows` addresses are initialized f32s.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn row_values(left: LiveMatrix, row0: usize, rows: usize, k: usize) -> __m256 {
    let at = |row: usize| -> f32 {
        if row >= rows {
            return 0.0;
        }
        let addr = left.base.wrapping_offset(
            ((row0 + row) as isize).wrapping_mul(left.row_stride)
                + (k as isize).wrapping_mul(left.col_stride),
        );
        // SAFETY: `row < rows` is inside the live window.
        unsafe { *addr.cast::<f32>() }
    };

    // Lane 0 is the last argument.
    _mm256_set_ps(at(7), at(6), at(5), at(4), at(3), at(2), at(1), at(0))
}

/// Up to 8 B lanes. Contiguous f32 uses one load; other strides load each lane.
///
/// # Safety
/// `lanes` elements at `base` with `stride` are initialized f32s.
#[target_feature(enable = "avx2,fma")]
unsafe fn b_lanes(base: *const u8, stride: isize, lanes: usize) -> __m256 {
    if stride == 4 && lanes == 8 {
        // SAFETY: eight contiguous f32s.
        return unsafe { _mm256_loadu_ps(base.cast()) };
    }

    let at = |lane: usize| -> f32 {
        if lane >= lanes {
            return 0.0;
        }
        // SAFETY: lane is inside the caller's live span.
        unsafe {
            *base
                .wrapping_offset(stride.wrapping_mul(lane as isize))
                .cast::<f32>()
        }
    };

    _mm256_set_ps(at(7), at(6), at(5), at(4), at(3), at(2), at(1), at(0))
}

/// # Safety
/// C spans the `rows` outputs.
#[target_feature(enable = "avx2,fma")]
unsafe fn load_rows_c(panel: Micro, row0: usize, rows: usize) -> __m256 {
    let at = |row: usize| -> f32 {
        if row >= rows {
            return 0.0;
        }
        // SAFETY: prior Kc wrote this output.
        unsafe { *c_ptr(panel, row0 + row, 0) }
    };

    _mm256_set_ps(at(7), at(6), at(5), at(4), at(3), at(2), at(1), at(0))
}

/// # Safety
/// Prior Kc wrote these C lanes.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn load_chunk_c(panel: Micro, col: usize, lanes: usize, rows: usize, acc: &mut [__m256; 6]) {
    for row in 0..rows {
        // SAFETY: this output lane is an initialized f32 inside the tile.
        acc[row] = unsafe { b_lanes(c_ptr(panel, row, col).cast(), panel.c_col, lanes) };
    }
}

/// # Safety
/// Exclusive destinations for these rows and the single N column.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn store_rows(panel: Micro, row0: usize, rows: usize, acc: __m256) {
    let mut tmp = [0f32; 8];

    // SAFETY: tmp is a full 8-lane store, then only live rows are published.
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };

    for row in 0..rows {
        // SAFETY: exclusive C element.
        unsafe { crate::ops::matmul::epilogue::scalar_store(panel, (row0 + row, 0), tmp[row]) };
    }
}

/// # Safety
/// Exclusive C for `rows` by `lanes` at `col`.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn store_chunk(panel: Micro, col: usize, lanes: usize, rows: usize, acc: &[__m256; 6]) {
    for row in 0..rows {
        if panel.c_col == 4 && lanes == 8 {
            // SAFETY: eight contiguous outputs.
            unsafe { crate::ops::matmul::epilogue::store_avx2(panel, (row, col), acc[row]) };
        } else {
            let mut tmp = [0f32; 8];
            // SAFETY: tmp holds one vector of this row's lanes.
            unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc[row]) };
            for lane in 0..lanes {
                // SAFETY: this output lane is exclusive to the tile.
                unsafe {
                    crate::ops::matmul::epilogue::scalar_store(panel, (row, col + lane), tmp[lane])
                };
            }
        }
    }
}
