//! AVX-512 direct panel and GEMV. Ascending-K FMA per output. Not executed here.

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    __m512, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m512, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
};

use super::microkernel::{Micro, c_ptr};
use super::pack::LiveMatrix;

/// Live-stride AVX-512 panel. N = 1 uses one lane per row.
///
/// # Safety
/// `avx512f`. Live panels span logical mr×kc and kc×nr. C is exclusive.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512_direct(left: LiveMatrix, right: LiveMatrix, panel: Micro) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }

    if panel.nr == 1 {
        // SAFETY: one chain per row.
        unsafe { gemv(left, right, panel) };
        return;
    }

    let mut col = 0usize;
    while col < panel.nr {
        let lanes = (panel.nr - col).min(16);
        // SAFETY: column chunk is inside the live N span.
        unsafe { column_chunk(left, right, panel, col, lanes) };
        col += 16;
    }
}

/// Packed N = 1 over the micro-panel layout.
///
/// # Safety
/// Packed A/B cover the logical panel. `avx512f`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512_gemv_packed(panel: Micro) {
    // SAFETY: packed pointers are the panel base.
    unsafe {
        gemv(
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

/// # Safety
/// Spans as for [`avx512_direct`].
#[target_feature(enable = "avx512f")]
unsafe fn gemv(left: LiveMatrix, right: LiveMatrix, panel: Micro) {
    let mut row0 = 0usize;
    while row0 < panel.mr {
        let rows = (panel.mr - row0).min(16);
        // SAFETY: rows stay inside mr.
        unsafe { gemv_rows(left, right, panel, row0, rows) };
        row0 += 16;
    }
}

/// # Safety
/// `row0 + rows ≤ mr`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::min_ident_chars, clippy::too_many_arguments)]
unsafe fn gemv_rows(left: LiveMatrix, right: LiveMatrix, panel: Micro, row0: usize, rows: usize) {
    // SAFETY: exclusive C and logical K.
    unsafe {
        let mut acc = if panel.load_c {
            gather_rows(c_ptr(panel, row0, 0).cast(), panel.c_row, 0, rows)
        } else {
            _mm512_setzero_ps()
        };

        for k in 0..panel.kc {
            let b_addr = right
                .base
                .wrapping_offset((k as isize).wrapping_mul(right.row_stride));
            let b = _mm512_set1_ps(*b_addr.cast::<f32>());
            let origin = left
                .base
                .wrapping_offset((k as isize).wrapping_mul(left.col_stride));
            let a = gather_rows(origin, left.row_stride, row0, rows);
            acc = _mm512_fmadd_ps(a, b, acc);
        }

        scatter_rows(panel, row0, rows, acc);
    }
}

/// # Safety
/// Column chunk stays inside the live N span.
#[target_feature(enable = "avx512f")]
#[allow(
    clippy::min_ident_chars,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]
unsafe fn column_chunk(
    left: LiveMatrix,
    right: LiveMatrix,
    panel: Micro,
    col: usize,
    lanes: usize,
) {
    let rows = panel.mr.min(14);
    let mut acc = [_mm512_setzero_ps(); 14];

    // SAFETY: live A/B and exclusive C.
    unsafe {
        if panel.load_c {
            for row in 0..rows {
                acc[row] = gather_cols(c_ptr(panel, row, col).cast(), panel.c_col, lanes);
            }
        }

        for k in 0..panel.kc {
            let b_addr = right.base.wrapping_offset(
                (k as isize).wrapping_mul(right.row_stride)
                    + (col as isize).wrapping_mul(right.col_stride),
            );
            let b = gather_cols(b_addr, right.col_stride, lanes);
            for row in 0..rows {
                let a_addr = left.base.wrapping_offset(
                    (row as isize).wrapping_mul(left.row_stride)
                        + (k as isize).wrapping_mul(left.col_stride),
                );
                let a = _mm512_set1_ps(*a_addr.cast::<f32>());
                acc[row] = _mm512_fmadd_ps(a, b, acc[row]);
            }
        }

        for row in 0..rows {
            scatter_cols(panel, row, col, lanes, acc[row]);
        }
    }
}

/// # Safety
/// `rows` strided f32s from `base` are initialized.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn gather_rows(base: *const u8, stride: isize, row0: usize, rows: usize) -> __m512 {
    let mut tmp = [0f32; 16];
    for row in 0..rows.min(16) {
        let addr = base.wrapping_offset(((row0 + row) as isize).wrapping_mul(stride));
        // SAFETY: row is inside the caller span.
        tmp[row] = unsafe { *addr.cast::<f32>() };
    }

    // SAFETY: tmp is sixteen initialized f32s.
    unsafe { _mm512_loadu_ps(tmp.as_ptr()) }
}

/// # Safety
/// `lanes` strided f32s from `base` are initialized.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn gather_cols(base: *const u8, stride: isize, lanes: usize) -> __m512 {
    if stride == 4 && lanes == 16 {
        // SAFETY: sixteen contiguous f32s.
        return unsafe { _mm512_loadu_ps(base.cast()) };
    }

    let mut tmp = [0f32; 16];
    for lane in 0..lanes.min(16) {
        // SAFETY: this lane is inside the caller span.
        tmp[lane] = unsafe {
            *base
                .wrapping_offset(stride.wrapping_mul(lane as isize))
                .cast::<f32>()
        };
    }

    // SAFETY: tmp is sixteen initialized f32s.
    unsafe { _mm512_loadu_ps(tmp.as_ptr()) }
}

/// # Safety
/// Exclusive C for these rows of the single column.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn scatter_rows(panel: Micro, row0: usize, rows: usize, acc: __m512) {
    let mut tmp = [0f32; 16];
    // SAFETY: tmp receives the live row lanes.
    unsafe { _mm512_storeu_ps(tmp.as_mut_ptr(), acc) };

    for row in 0..rows {
        // SAFETY: this output row is exclusive.
        unsafe { crate::ops::matmul::epilogue::scalar_store(panel, (row0 + row, 0), tmp[row]) };
    }
}

/// # Safety
/// Exclusive C for `lanes` outputs at `col`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn scatter_cols(panel: Micro, row: usize, col: usize, lanes: usize, acc: __m512) {
    if panel.c_col == 4 && lanes == 16 {
        // SAFETY: sixteen contiguous exclusive outputs.
        unsafe { crate::ops::matmul::epilogue::store_avx512(panel, (row, col), acc) };
        return;
    }

    let mut tmp = [0f32; 16];
    // SAFETY: tmp receives this row's lanes.
    unsafe { _mm512_storeu_ps(tmp.as_mut_ptr(), acc) };

    for lane in 0..lanes {
        // SAFETY: this output lane is exclusive.
        unsafe { crate::ops::matmul::epilogue::scalar_store(panel, (row, col + lane), tmp[lane]) };
    }
}
