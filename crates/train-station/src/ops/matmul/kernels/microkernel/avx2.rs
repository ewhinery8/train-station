//! AVX2+FMA packed microkernels: full 6×16, GEMV, and multi-row edges.

#[cfg(target_arch = "x86")]
use std::arch::x86::{_mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{_mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};

use super::{Micro, c_ptr};
use crate::ops::matmul::kernels::direct_avx2::{avx2_gemv_packed, avx2_packed_rows};

/// AVX2+FMA 6×16 packed microkernel. N = 1 and partial tiles stay on the same chain.
///
/// # Safety
/// AVX2+FMA3 present. Packed A is `mr×kc` with `mr≤6`; B is `kc×nr` with
/// `nr≤16`. C exclusive. Logical `kc` only.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_6x16(panel: Micro) {
    if panel.mr == 0 || panel.nr == 0 || panel.kc == 0 {
        return;
    }

    if panel.nr == 1 {
        // SAFETY: packed N = 1; row-SIMD GEMV.
        unsafe { avx2_gemv_packed(panel) };
        return;
    }

    if panel.mr == 6 && panel.nr == 16 && panel.c_col == 4 {
        // SAFETY: full tile, contiguous N.
        unsafe { avx2_full_6x16(panel) };
    } else {
        // SAFETY: multi-row edge; logical lanes only.
        unsafe { avx2_packed_rows(panel) };
    }
}

/// # Safety
/// Full 6×16 tile; AVX2+FMA3; `c_col == 4`; packed pointers as in [`avx2_6x16`].
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_full_6x16(panel: Micro) {
    let mut acc00 = _mm256_setzero_ps();
    let mut acc01 = _mm256_setzero_ps();
    let mut acc10 = _mm256_setzero_ps();
    let mut acc11 = _mm256_setzero_ps();
    let mut acc20 = _mm256_setzero_ps();
    let mut acc21 = _mm256_setzero_ps();
    let mut acc30 = _mm256_setzero_ps();
    let mut acc31 = _mm256_setzero_ps();
    let mut acc40 = _mm256_setzero_ps();
    let mut acc41 = _mm256_setzero_ps();
    let mut acc50 = _mm256_setzero_ps();
    let mut acc51 = _mm256_setzero_ps();

    // SAFETY: C was written by the prior Kc panel when load_c; pack spans kc.
    unsafe {
        if panel.load_c {
            acc00 = _mm256_loadu_ps(c_ptr(panel, 0, 0));
            acc01 = _mm256_loadu_ps(c_ptr(panel, 0, 8));
            acc10 = _mm256_loadu_ps(c_ptr(panel, 1, 0));
            acc11 = _mm256_loadu_ps(c_ptr(panel, 1, 8));
            acc20 = _mm256_loadu_ps(c_ptr(panel, 2, 0));
            acc21 = _mm256_loadu_ps(c_ptr(panel, 2, 8));
            acc30 = _mm256_loadu_ps(c_ptr(panel, 3, 0));
            acc31 = _mm256_loadu_ps(c_ptr(panel, 3, 8));
            acc40 = _mm256_loadu_ps(c_ptr(panel, 4, 0));
            acc41 = _mm256_loadu_ps(c_ptr(panel, 4, 8));
            acc50 = _mm256_loadu_ps(c_ptr(panel, 5, 0));
            acc51 = _mm256_loadu_ps(c_ptr(panel, 5, 8));
        }

        let mut left = panel.packed_a;
        let mut right = panel.packed_b;
        for _ in 0..panel.kc {
            let b0 = _mm256_loadu_ps(right);
            let b1 = _mm256_loadu_ps(right.add(8));
            let a0 = _mm256_broadcast_ss(&*left);
            acc00 = _mm256_fmadd_ps(a0, b0, acc00);
            acc01 = _mm256_fmadd_ps(a0, b1, acc01);
            let a1 = _mm256_broadcast_ss(&*left.add(1));
            acc10 = _mm256_fmadd_ps(a1, b0, acc10);
            acc11 = _mm256_fmadd_ps(a1, b1, acc11);
            let a2 = _mm256_broadcast_ss(&*left.add(2));
            acc20 = _mm256_fmadd_ps(a2, b0, acc20);
            acc21 = _mm256_fmadd_ps(a2, b1, acc21);
            let a3 = _mm256_broadcast_ss(&*left.add(3));
            acc30 = _mm256_fmadd_ps(a3, b0, acc30);
            acc31 = _mm256_fmadd_ps(a3, b1, acc31);
            let a4 = _mm256_broadcast_ss(&*left.add(4));
            acc40 = _mm256_fmadd_ps(a4, b0, acc40);
            acc41 = _mm256_fmadd_ps(a4, b1, acc41);
            let a5 = _mm256_broadcast_ss(&*left.add(5));
            acc50 = _mm256_fmadd_ps(a5, b0, acc50);
            acc51 = _mm256_fmadd_ps(a5, b1, acc51);
            left = left.add(panel.a_stride);
            right = right.add(panel.b_stride);
        }

        crate::ops::matmul::epilogue::store_avx2(panel, (0, 0), acc00);
        crate::ops::matmul::epilogue::store_avx2(panel, (0, 8), acc01);
        crate::ops::matmul::epilogue::store_avx2(panel, (1, 0), acc10);
        crate::ops::matmul::epilogue::store_avx2(panel, (1, 8), acc11);
        crate::ops::matmul::epilogue::store_avx2(panel, (2, 0), acc20);
        crate::ops::matmul::epilogue::store_avx2(panel, (2, 8), acc21);
        crate::ops::matmul::epilogue::store_avx2(panel, (3, 0), acc30);
        crate::ops::matmul::epilogue::store_avx2(panel, (3, 8), acc31);
        crate::ops::matmul::epilogue::store_avx2(panel, (4, 0), acc40);
        crate::ops::matmul::epilogue::store_avx2(panel, (4, 8), acc41);
        crate::ops::matmul::epilogue::store_avx2(panel, (5, 0), acc50);
        crate::ops::matmul::epilogue::store_avx2(panel, (5, 8), acc51);
    }
}
