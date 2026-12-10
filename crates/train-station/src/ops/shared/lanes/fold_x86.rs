//! [`FoldLanes`] for the x86 registers.

use crate::ops::shared::arch;
use crate::ops::shared::lanes::fold::{DivideBy, FoldLanes};
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, F64x2, F64x4, F64x8, Lanes, WideLanes};

/// Lane zero plus lane two, lane one plus lane three, then their sum.
#[inline(always)]
fn fold_128(lanes: arch::__m128) -> f32 {
    // SAFETY: SSE2 intrinsics on registers.
    unsafe {
        let pairs = arch::_mm_add_ps(lanes, arch::_mm_movehl_ps(lanes, lanes));
        let odd = arch::_mm_shuffle_ps(pairs, pairs, 1);
        arch::_mm_cvtss_f32(arch::_mm_add_ss(pairs, odd))
    }
}

/// Lane zero plus lane one.
#[inline(always)]
fn fold_128d(lanes: arch::__m128d) -> f64 {
    // SAFETY: SSE2 intrinsics on registers.
    unsafe { arch::_mm_cvtsd_f64(arch::_mm_add_sd(lanes, arch::_mm_unpackhi_pd(lanes, lanes))) }
}

impl FoldLanes for F32x4 {
    #[inline(always)]
    fn fold(self) -> f32 {
        // SAFETY: SSE2 cast of a register.
        fold_128(unsafe { arch::_mm_castsi128_ps(Lanes::to_bits(self)) })
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        Lanes::map_wide(self, DivideBy(count))
    }
}

impl FoldLanes for F32x8 {
    #[inline(always)]
    fn fold(self) -> f32 {
        // SAFETY: AVX intrinsics on registers; the caller's target features include AVX2.
        unsafe {
            let lanes = arch::_mm256_castsi256_ps(Lanes::to_bits(self));
            let low = arch::_mm256_castps256_ps128(lanes);
            fold_128(arch::_mm_add_ps(low, arch::_mm256_extractf128_ps(lanes, 1)))
        }
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        Lanes::map_wide(self, DivideBy(count))
    }
}

impl FoldLanes for F32x16 {
    #[inline(always)]
    fn fold(self) -> f32 {
        // SAFETY: AVX-512F intrinsics on registers; the caller's target features include it.
        unsafe {
            let lanes = arch::_mm512_castsi512_ps(Lanes::to_bits(self));
            let low = arch::_mm512_castps512_ps256(lanes);
            let high = arch::_mm256_castpd_ps(arch::_mm512_extractf64x4_pd(
                arch::_mm512_castps_pd(lanes),
                1,
            ));
            let w = arch::_mm256_add_ps(low, high);
            let half = arch::_mm256_castps256_ps128(w);
            fold_128(arch::_mm_add_ps(half, arch::_mm256_extractf128_ps(w, 1)))
        }
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        Lanes::map_wide(self, DivideBy(count))
    }
}

impl FoldLanes for F64x2 {
    #[inline(always)]
    fn fold(self) -> f64 {
        fold_128d(self.0)
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        WideLanes::div(self, <Self as WideLanes>::splat(count))
    }
}

impl FoldLanes for F64x4 {
    #[inline(always)]
    fn fold(self) -> f64 {
        // SAFETY: AVX intrinsics on registers; the caller's target features include AVX2.
        unsafe {
            let low = arch::_mm256_castpd256_pd128(self.0);
            fold_128d(arch::_mm_add_pd(
                low,
                arch::_mm256_extractf128_pd(self.0, 1),
            ))
        }
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        WideLanes::div(self, <Self as WideLanes>::splat(count))
    }
}

impl FoldLanes for F64x8 {
    #[inline(always)]
    fn fold(self) -> f64 {
        // SAFETY: AVX-512F intrinsics on registers; the caller's target features include it.
        unsafe {
            let low = arch::_mm512_castpd512_pd256(self.0);
            let w = arch::_mm256_add_pd(low, arch::_mm512_extractf64x4_pd(self.0, 1));
            let half = arch::_mm256_castpd256_pd128(w);
            fold_128d(arch::_mm_add_pd(half, arch::_mm256_extractf128_pd(w, 1)))
        }
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        WideLanes::div(self, <Self as WideLanes>::splat(count))
    }
}
