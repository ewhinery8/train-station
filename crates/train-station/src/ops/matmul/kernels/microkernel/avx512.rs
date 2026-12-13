//! AVX-512 packed microkernels: 14×32 and 6×64 register tiles, multi-row edges.

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    __m512, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m512, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
};

use super::{Micro, c_ptr};

/// AVX-512 14×32. Edges keep every live row resident across K.
///
/// # Safety
/// `avx512f` present. Packed panels and exclusive C as for AVX2.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512_14x32(panel: Micro) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }

    if panel.nr == 1 {
        // SAFETY: packed N = 1; row-SIMD GEMV.
        unsafe { crate::ops::matmul::kernels::direct_avx512::avx512_gemv_packed(panel) };
        return;
    }

    if panel.mr == 14 && panel.nr == 32 && panel.c_col == 4 {
        // SAFETY: full 14×32 tile in registers across Kc.
        unsafe { avx512_full_14x32(panel) };
    } else {
        // SAFETY: multi-row edge over logical nr.
        unsafe { avx512_rows(panel) };
    }
}

/// AVX-512 6×64 packed microkernel.
///
/// # Safety
/// `avx512f` present.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512_6x64(panel: Micro) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }

    if panel.nr == 1 {
        // SAFETY: packed N = 1; row-SIMD GEMV.
        unsafe { crate::ops::matmul::kernels::direct_avx512::avx512_gemv_packed(panel) };
        return;
    }

    if panel.mr == 6 && panel.nr == 64 && panel.c_col == 4 {
        // SAFETY: full 6×64 tile.
        unsafe { avx512_full_6x64(panel) };
    } else {
        // SAFETY: multi-row 16-wide chunks.
        unsafe { avx512_rows(panel) };
    }
}

/// One 14×32 accumulator tile resident across the whole Kc loop (28 zmm + 2 B + 1 A).
///
/// # Safety
/// Full 14×32; `avx512f`; `c_col == 4`; packed pointers valid for logical kc.
#[target_feature(enable = "avx512f")]
unsafe fn avx512_full_14x32(panel: Micro) {
    let mut a00 = _mm512_setzero_ps();
    let mut a01 = _mm512_setzero_ps();
    let mut a10 = _mm512_setzero_ps();
    let mut a11 = _mm512_setzero_ps();
    let mut a20 = _mm512_setzero_ps();
    let mut a21 = _mm512_setzero_ps();
    let mut a30 = _mm512_setzero_ps();
    let mut a31 = _mm512_setzero_ps();
    let mut a40 = _mm512_setzero_ps();
    let mut a41 = _mm512_setzero_ps();
    let mut a50 = _mm512_setzero_ps();
    let mut a51 = _mm512_setzero_ps();
    let mut a60 = _mm512_setzero_ps();
    let mut a61 = _mm512_setzero_ps();
    let mut a70 = _mm512_setzero_ps();
    let mut a71 = _mm512_setzero_ps();
    let mut a80 = _mm512_setzero_ps();
    let mut a81 = _mm512_setzero_ps();
    let mut a90 = _mm512_setzero_ps();
    let mut a91 = _mm512_setzero_ps();
    let mut aa0 = _mm512_setzero_ps();
    let mut aa1 = _mm512_setzero_ps();
    let mut ab0 = _mm512_setzero_ps();
    let mut ab1 = _mm512_setzero_ps();
    let mut ac0 = _mm512_setzero_ps();
    let mut ac1 = _mm512_setzero_ps();
    let mut ad0 = _mm512_setzero_ps();
    let mut ad1 = _mm512_setzero_ps();

    // SAFETY: load_c implies prior Kc wrote these C tiles.
    unsafe {
        if panel.load_c {
            a00 = _mm512_loadu_ps(c_ptr(panel, 0, 0));
            a01 = _mm512_loadu_ps(c_ptr(panel, 0, 16));
            a10 = _mm512_loadu_ps(c_ptr(panel, 1, 0));
            a11 = _mm512_loadu_ps(c_ptr(panel, 1, 16));
            a20 = _mm512_loadu_ps(c_ptr(panel, 2, 0));
            a21 = _mm512_loadu_ps(c_ptr(panel, 2, 16));
            a30 = _mm512_loadu_ps(c_ptr(panel, 3, 0));
            a31 = _mm512_loadu_ps(c_ptr(panel, 3, 16));
            a40 = _mm512_loadu_ps(c_ptr(panel, 4, 0));
            a41 = _mm512_loadu_ps(c_ptr(panel, 4, 16));
            a50 = _mm512_loadu_ps(c_ptr(panel, 5, 0));
            a51 = _mm512_loadu_ps(c_ptr(panel, 5, 16));
            a60 = _mm512_loadu_ps(c_ptr(panel, 6, 0));
            a61 = _mm512_loadu_ps(c_ptr(panel, 6, 16));
            a70 = _mm512_loadu_ps(c_ptr(panel, 7, 0));
            a71 = _mm512_loadu_ps(c_ptr(panel, 7, 16));
            a80 = _mm512_loadu_ps(c_ptr(panel, 8, 0));
            a81 = _mm512_loadu_ps(c_ptr(panel, 8, 16));
            a90 = _mm512_loadu_ps(c_ptr(panel, 9, 0));
            a91 = _mm512_loadu_ps(c_ptr(panel, 9, 16));
            aa0 = _mm512_loadu_ps(c_ptr(panel, 10, 0));
            aa1 = _mm512_loadu_ps(c_ptr(panel, 10, 16));
            ab0 = _mm512_loadu_ps(c_ptr(panel, 11, 0));
            ab1 = _mm512_loadu_ps(c_ptr(panel, 11, 16));
            ac0 = _mm512_loadu_ps(c_ptr(panel, 12, 0));
            ac1 = _mm512_loadu_ps(c_ptr(panel, 12, 16));
            ad0 = _mm512_loadu_ps(c_ptr(panel, 13, 0));
            ad1 = _mm512_loadu_ps(c_ptr(panel, 13, 16));
        }

        let mut left = panel.packed_a;
        let mut right = panel.packed_b;
        for _ in 0..panel.kc {
            let b0 = _mm512_loadu_ps(right);
            let b1 = _mm512_loadu_ps(right.add(16));
            let v0 = _mm512_set1_ps(*left);
            a00 = _mm512_fmadd_ps(v0, b0, a00);
            a01 = _mm512_fmadd_ps(v0, b1, a01);
            let v1 = _mm512_set1_ps(*left.add(1));
            a10 = _mm512_fmadd_ps(v1, b0, a10);
            a11 = _mm512_fmadd_ps(v1, b1, a11);
            let v2 = _mm512_set1_ps(*left.add(2));
            a20 = _mm512_fmadd_ps(v2, b0, a20);
            a21 = _mm512_fmadd_ps(v2, b1, a21);
            let v3 = _mm512_set1_ps(*left.add(3));
            a30 = _mm512_fmadd_ps(v3, b0, a30);
            a31 = _mm512_fmadd_ps(v3, b1, a31);
            let v4 = _mm512_set1_ps(*left.add(4));
            a40 = _mm512_fmadd_ps(v4, b0, a40);
            a41 = _mm512_fmadd_ps(v4, b1, a41);
            let v5 = _mm512_set1_ps(*left.add(5));
            a50 = _mm512_fmadd_ps(v5, b0, a50);
            a51 = _mm512_fmadd_ps(v5, b1, a51);
            let v6 = _mm512_set1_ps(*left.add(6));
            a60 = _mm512_fmadd_ps(v6, b0, a60);
            a61 = _mm512_fmadd_ps(v6, b1, a61);
            let v7 = _mm512_set1_ps(*left.add(7));
            a70 = _mm512_fmadd_ps(v7, b0, a70);
            a71 = _mm512_fmadd_ps(v7, b1, a71);
            let v8 = _mm512_set1_ps(*left.add(8));
            a80 = _mm512_fmadd_ps(v8, b0, a80);
            a81 = _mm512_fmadd_ps(v8, b1, a81);
            let v9 = _mm512_set1_ps(*left.add(9));
            a90 = _mm512_fmadd_ps(v9, b0, a90);
            a91 = _mm512_fmadd_ps(v9, b1, a91);
            let va = _mm512_set1_ps(*left.add(10));
            aa0 = _mm512_fmadd_ps(va, b0, aa0);
            aa1 = _mm512_fmadd_ps(va, b1, aa1);
            let vb = _mm512_set1_ps(*left.add(11));
            ab0 = _mm512_fmadd_ps(vb, b0, ab0);
            ab1 = _mm512_fmadd_ps(vb, b1, ab1);
            let vc = _mm512_set1_ps(*left.add(12));
            ac0 = _mm512_fmadd_ps(vc, b0, ac0);
            ac1 = _mm512_fmadd_ps(vc, b1, ac1);
            let vd = _mm512_set1_ps(*left.add(13));
            ad0 = _mm512_fmadd_ps(vd, b0, ad0);
            ad1 = _mm512_fmadd_ps(vd, b1, ad1);
            left = left.add(panel.a_stride);
            right = right.add(panel.b_stride);
        }

        crate::ops::matmul::epilogue::store_avx512(panel, (0, 0), a00);
        crate::ops::matmul::epilogue::store_avx512(panel, (0, 16), a01);
        crate::ops::matmul::epilogue::store_avx512(panel, (1, 0), a10);
        crate::ops::matmul::epilogue::store_avx512(panel, (1, 16), a11);
        crate::ops::matmul::epilogue::store_avx512(panel, (2, 0), a20);
        crate::ops::matmul::epilogue::store_avx512(panel, (2, 16), a21);
        crate::ops::matmul::epilogue::store_avx512(panel, (3, 0), a30);
        crate::ops::matmul::epilogue::store_avx512(panel, (3, 16), a31);
        crate::ops::matmul::epilogue::store_avx512(panel, (4, 0), a40);
        crate::ops::matmul::epilogue::store_avx512(panel, (4, 16), a41);
        crate::ops::matmul::epilogue::store_avx512(panel, (5, 0), a50);
        crate::ops::matmul::epilogue::store_avx512(panel, (5, 16), a51);
        crate::ops::matmul::epilogue::store_avx512(panel, (6, 0), a60);
        crate::ops::matmul::epilogue::store_avx512(panel, (6, 16), a61);
        crate::ops::matmul::epilogue::store_avx512(panel, (7, 0), a70);
        crate::ops::matmul::epilogue::store_avx512(panel, (7, 16), a71);
        crate::ops::matmul::epilogue::store_avx512(panel, (8, 0), a80);
        crate::ops::matmul::epilogue::store_avx512(panel, (8, 16), a81);
        crate::ops::matmul::epilogue::store_avx512(panel, (9, 0), a90);
        crate::ops::matmul::epilogue::store_avx512(panel, (9, 16), a91);
        crate::ops::matmul::epilogue::store_avx512(panel, (10, 0), aa0);
        crate::ops::matmul::epilogue::store_avx512(panel, (10, 16), aa1);
        crate::ops::matmul::epilogue::store_avx512(panel, (11, 0), ab0);
        crate::ops::matmul::epilogue::store_avx512(panel, (11, 16), ab1);
        crate::ops::matmul::epilogue::store_avx512(panel, (12, 0), ac0);
        crate::ops::matmul::epilogue::store_avx512(panel, (12, 16), ac1);
        crate::ops::matmul::epilogue::store_avx512(panel, (13, 0), ad0);
        crate::ops::matmul::epilogue::store_avx512(panel, (13, 16), ad1);
    }
}

/// # Safety
/// Full 6×64; avx512f; contiguous N.
#[target_feature(enable = "avx512f")]
unsafe fn avx512_full_6x64(panel: Micro) {
    let mut r0c0 = _mm512_setzero_ps();
    let mut r0c1 = _mm512_setzero_ps();
    let mut r0c2 = _mm512_setzero_ps();
    let mut r0c3 = _mm512_setzero_ps();
    let mut r1c0 = _mm512_setzero_ps();
    let mut r1c1 = _mm512_setzero_ps();
    let mut r1c2 = _mm512_setzero_ps();
    let mut r1c3 = _mm512_setzero_ps();
    let mut r2c0 = _mm512_setzero_ps();
    let mut r2c1 = _mm512_setzero_ps();
    let mut r2c2 = _mm512_setzero_ps();
    let mut r2c3 = _mm512_setzero_ps();
    let mut r3c0 = _mm512_setzero_ps();
    let mut r3c1 = _mm512_setzero_ps();
    let mut r3c2 = _mm512_setzero_ps();
    let mut r3c3 = _mm512_setzero_ps();
    let mut r4c0 = _mm512_setzero_ps();
    let mut r4c1 = _mm512_setzero_ps();
    let mut r4c2 = _mm512_setzero_ps();
    let mut r4c3 = _mm512_setzero_ps();
    let mut r5c0 = _mm512_setzero_ps();
    let mut r5c1 = _mm512_setzero_ps();
    let mut r5c2 = _mm512_setzero_ps();
    let mut r5c3 = _mm512_setzero_ps();

    // SAFETY: C/pack spans for the full 6×64 tile.
    unsafe {
        if panel.load_c {
            r0c0 = _mm512_loadu_ps(c_ptr(panel, 0, 0));
            r0c1 = _mm512_loadu_ps(c_ptr(panel, 0, 16));
            r0c2 = _mm512_loadu_ps(c_ptr(panel, 0, 32));
            r0c3 = _mm512_loadu_ps(c_ptr(panel, 0, 48));
            r1c0 = _mm512_loadu_ps(c_ptr(panel, 1, 0));
            r1c1 = _mm512_loadu_ps(c_ptr(panel, 1, 16));
            r1c2 = _mm512_loadu_ps(c_ptr(panel, 1, 32));
            r1c3 = _mm512_loadu_ps(c_ptr(panel, 1, 48));
            r2c0 = _mm512_loadu_ps(c_ptr(panel, 2, 0));
            r2c1 = _mm512_loadu_ps(c_ptr(panel, 2, 16));
            r2c2 = _mm512_loadu_ps(c_ptr(panel, 2, 32));
            r2c3 = _mm512_loadu_ps(c_ptr(panel, 2, 48));
            r3c0 = _mm512_loadu_ps(c_ptr(panel, 3, 0));
            r3c1 = _mm512_loadu_ps(c_ptr(panel, 3, 16));
            r3c2 = _mm512_loadu_ps(c_ptr(panel, 3, 32));
            r3c3 = _mm512_loadu_ps(c_ptr(panel, 3, 48));
            r4c0 = _mm512_loadu_ps(c_ptr(panel, 4, 0));
            r4c1 = _mm512_loadu_ps(c_ptr(panel, 4, 16));
            r4c2 = _mm512_loadu_ps(c_ptr(panel, 4, 32));
            r4c3 = _mm512_loadu_ps(c_ptr(panel, 4, 48));
            r5c0 = _mm512_loadu_ps(c_ptr(panel, 5, 0));
            r5c1 = _mm512_loadu_ps(c_ptr(panel, 5, 16));
            r5c2 = _mm512_loadu_ps(c_ptr(panel, 5, 32));
            r5c3 = _mm512_loadu_ps(c_ptr(panel, 5, 48));
        }

        let mut left = panel.packed_a;
        let mut right = panel.packed_b;
        for _ in 0..panel.kc {
            let b0 = _mm512_loadu_ps(right);
            let b1 = _mm512_loadu_ps(right.add(16));
            let b2 = _mm512_loadu_ps(right.add(32));
            let b3 = _mm512_loadu_ps(right.add(48));
            let v0 = _mm512_set1_ps(*left);
            r0c0 = _mm512_fmadd_ps(v0, b0, r0c0);
            r0c1 = _mm512_fmadd_ps(v0, b1, r0c1);
            r0c2 = _mm512_fmadd_ps(v0, b2, r0c2);
            r0c3 = _mm512_fmadd_ps(v0, b3, r0c3);
            let v1 = _mm512_set1_ps(*left.add(1));
            r1c0 = _mm512_fmadd_ps(v1, b0, r1c0);
            r1c1 = _mm512_fmadd_ps(v1, b1, r1c1);
            r1c2 = _mm512_fmadd_ps(v1, b2, r1c2);
            r1c3 = _mm512_fmadd_ps(v1, b3, r1c3);
            let v2 = _mm512_set1_ps(*left.add(2));
            r2c0 = _mm512_fmadd_ps(v2, b0, r2c0);
            r2c1 = _mm512_fmadd_ps(v2, b1, r2c1);
            r2c2 = _mm512_fmadd_ps(v2, b2, r2c2);
            r2c3 = _mm512_fmadd_ps(v2, b3, r2c3);
            let v3 = _mm512_set1_ps(*left.add(3));
            r3c0 = _mm512_fmadd_ps(v3, b0, r3c0);
            r3c1 = _mm512_fmadd_ps(v3, b1, r3c1);
            r3c2 = _mm512_fmadd_ps(v3, b2, r3c2);
            r3c3 = _mm512_fmadd_ps(v3, b3, r3c3);
            let v4 = _mm512_set1_ps(*left.add(4));
            r4c0 = _mm512_fmadd_ps(v4, b0, r4c0);
            r4c1 = _mm512_fmadd_ps(v4, b1, r4c1);
            r4c2 = _mm512_fmadd_ps(v4, b2, r4c2);
            r4c3 = _mm512_fmadd_ps(v4, b3, r4c3);
            let v5 = _mm512_set1_ps(*left.add(5));
            r5c0 = _mm512_fmadd_ps(v5, b0, r5c0);
            r5c1 = _mm512_fmadd_ps(v5, b1, r5c1);
            r5c2 = _mm512_fmadd_ps(v5, b2, r5c2);
            r5c3 = _mm512_fmadd_ps(v5, b3, r5c3);
            left = left.add(panel.a_stride);
            right = right.add(panel.b_stride);
        }

        crate::ops::matmul::epilogue::store_avx512(panel, (0, 0), r0c0);
        crate::ops::matmul::epilogue::store_avx512(panel, (0, 16), r0c1);
        crate::ops::matmul::epilogue::store_avx512(panel, (0, 32), r0c2);
        crate::ops::matmul::epilogue::store_avx512(panel, (0, 48), r0c3);
        crate::ops::matmul::epilogue::store_avx512(panel, (1, 0), r1c0);
        crate::ops::matmul::epilogue::store_avx512(panel, (1, 16), r1c1);
        crate::ops::matmul::epilogue::store_avx512(panel, (1, 32), r1c2);
        crate::ops::matmul::epilogue::store_avx512(panel, (1, 48), r1c3);
        crate::ops::matmul::epilogue::store_avx512(panel, (2, 0), r2c0);
        crate::ops::matmul::epilogue::store_avx512(panel, (2, 16), r2c1);
        crate::ops::matmul::epilogue::store_avx512(panel, (2, 32), r2c2);
        crate::ops::matmul::epilogue::store_avx512(panel, (2, 48), r2c3);
        crate::ops::matmul::epilogue::store_avx512(panel, (3, 0), r3c0);
        crate::ops::matmul::epilogue::store_avx512(panel, (3, 16), r3c1);
        crate::ops::matmul::epilogue::store_avx512(panel, (3, 32), r3c2);
        crate::ops::matmul::epilogue::store_avx512(panel, (3, 48), r3c3);
        crate::ops::matmul::epilogue::store_avx512(panel, (4, 0), r4c0);
        crate::ops::matmul::epilogue::store_avx512(panel, (4, 16), r4c1);
        crate::ops::matmul::epilogue::store_avx512(panel, (4, 32), r4c2);
        crate::ops::matmul::epilogue::store_avx512(panel, (4, 48), r4c3);
        crate::ops::matmul::epilogue::store_avx512(panel, (5, 0), r5c0);
        crate::ops::matmul::epilogue::store_avx512(panel, (5, 16), r5c1);
        crate::ops::matmul::epilogue::store_avx512(panel, (5, 32), r5c2);
        crate::ops::matmul::epilogue::store_avx512(panel, (5, 48), r5c3);
    }
}

/// All live rows stay resident across K for one 16-wide column chunk.
///
/// # Safety
/// `avx512f`. Packed A/B cover logical mr×kc and kc×nr. C is exclusive.
#[target_feature(enable = "avx512f")]
unsafe fn avx512_rows(panel: Micro) {
    let mut col = 0usize;
    while col < panel.nr {
        let width = (panel.nr - col).min(16);
        // SAFETY: this chunk is inside the packed panel.
        unsafe { avx512_row_chunk(panel, col, width) };
        col += 16;
    }
}

/// # Safety
/// `col + width` stays inside the packed B panel and exclusive C.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx512_row_chunk(panel: Micro, col: usize, width: usize) {
    let rows = panel.mr.min(14);
    let mut acc = [_mm512_setzero_ps(); 14];

    // SAFETY: packed panels and exclusive C.
    unsafe {
        if panel.load_c {
            for row in 0..rows {
                acc[row] = if panel.c_col == 4 && width == 16 {
                    _mm512_loadu_ps(c_ptr(panel, row, col))
                } else {
                    load_strided(panel, row, col, width)
                };
            }
        }

        let mut left = panel.packed_a;
        let mut right = panel.packed_b.add(col);
        for _ in 0..panel.kc {
            let bv = if width == 16 {
                _mm512_loadu_ps(right)
            } else {
                load_packed(right, width)
            };
            for row in 0..rows {
                let av = _mm512_set1_ps(*left.add(row));
                acc[row] = _mm512_fmadd_ps(av, bv, acc[row]);
            }
            left = left.add(panel.a_stride);
            right = right.add(panel.b_stride);
        }

        for row in 0..rows {
            if panel.c_col == 4 && width == 16 {
                crate::ops::matmul::epilogue::store_avx512(panel, (row, col), acc[row]);
            } else {
                store_strided(panel, row, col, width, acc[row]);
            }
        }
    }
}

/// # Safety
/// `ptr` has `width` initialized f32s. `width ≤ 16`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn load_packed(ptr: *const f32, width: usize) -> __m512 {
    let mut tmp = [0f32; 16];
    for lane in 0..width {
        // SAFETY: the micro-panel holds this lane.
        tmp[lane] = unsafe { *ptr.add(lane) };
    }

    // SAFETY: tmp is 16 aligned-enough f32s for an unaligned load.
    unsafe { _mm512_loadu_ps(tmp.as_ptr()) }
}

/// # Safety
/// Prior Kc wrote these strided outputs.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn load_strided(panel: Micro, row: usize, col: usize, width: usize) -> __m512 {
    let mut tmp = [0f32; 16];
    for lane in 0..width {
        // SAFETY: prior Kc wrote this output lane.
        tmp[lane] = unsafe { *c_ptr(panel, row, col + lane) };
    }

    // SAFETY: tmp is sixteen initialized f32s.
    unsafe { _mm512_loadu_ps(tmp.as_ptr()) }
}

/// # Safety
/// Exclusive strided outputs.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn store_strided(panel: Micro, row: usize, col: usize, width: usize, acc: __m512) {
    let mut tmp = [0f32; 16];
    // SAFETY: tmp receives this row's lanes.
    unsafe { _mm512_storeu_ps(tmp.as_mut_ptr(), acc) };
    for lane in 0..width {
        // SAFETY: the output lane is exclusive to this tile.
        unsafe { crate::ops::matmul::epilogue::scalar_store(panel, (row, col + lane), tmp[lane]) };
    }
}
