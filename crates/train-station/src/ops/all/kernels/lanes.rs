//! F32 and byte truth comparison tiles for all/any.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _CMP_EQ_OQ, _mm_cmpeq_epi8, _mm_cmpeq_ps, _mm_loadu_ps, _mm_loadu_si128, _mm_movemask_epi8,
    _mm_movemask_ps, _mm_setzero_ps, _mm_setzero_si128, _mm256_cmp_ps, _mm256_cmpeq_epi8,
    _mm256_loadu_ps, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_movemask_ps,
    _mm256_setzero_ps, _mm256_setzero_si256,
};

use crate::ops::shared::simd::Isa;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::all) struct TruthTile {
    pub(in crate::ops::all) pointer: *const u8,
    pub(in crate::ops::all) stride: usize,
    pub(in crate::ops::all) steps: usize,
    pub(in crate::ops::all) float: bool,
    pub(in crate::ops::all) every: bool,
    pub(in crate::ops::all) independent: bool,
}

#[inline]
pub(in crate::ops::all) fn lane_width(isa: Option<Isa>, float: bool) -> usize {
    if !cfg!(target_arch = "x86_64") {
        return 1;
    }

    match (isa, float) {
        (Some(Isa::Sse), true) => 4,
        (Some(Isa::Sse), false) => 16,
        (Some(Isa::Avx2), true) => 8,
        (Some(Isa::Avx2), false) => 32,
        _ => 1,
    }
}

#[inline]
pub(in crate::ops::all) fn full_mask(width: usize) -> u32 {
    u32::MAX >> (32 - width)
}

/// # Safety
/// The selected ISA is host-available and every complete tile vector is readable
/// for the duration of this call, with native F32 alignment when `float` is true.
pub(in crate::ops::all) unsafe fn scan_tile(tile: TruthTile, isa: Option<Isa>) -> u32 {
    #[cfg(target_arch = "x86_64")]
    match isa {
        Some(Isa::Sse) => {
            // SAFETY: the caller proved SSE2 and complete tile bounds.
            return unsafe { scan_sse(tile) };
        }
        Some(Isa::Avx2) => {
            // SAFETY: the caller proved AVX2 and complete tile bounds.
            return unsafe { scan_avx2(tile) };
        }
        _ => {}
    }

    let _ = (
        tile.pointer,
        tile.stride,
        tile.steps,
        tile.float,
        tile.every,
        tile.independent,
        isa,
    );
    unreachable!("only SSE2 and AVX2 have truth tiles")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
/// Every tile vector is readable and SSE2 is host-available.
unsafe fn scan_sse(tile: TruthTile) -> u32 {
    let valid = full_mask(if tile.float { 4 } else { 16 });
    let mut accumulated = if tile.every { valid } else { 0 };

    // SAFETY: each loop iteration loads a complete vector within the caller's tile.
    unsafe {
        if tile.float {
            for step in 0..tile.steps {
                let values = _mm_loadu_ps(tile.pointer.add(step * tile.stride).cast());
                let zeros = _mm_movemask_ps(_mm_cmpeq_ps(values, _mm_setzero_ps())) as u32;
                let truth = !zeros & valid;
                accumulated = if tile.every {
                    accumulated & truth
                } else {
                    accumulated | truth
                };
                if decided(tile, accumulated, valid) {
                    break;
                }
            }
        } else {
            for step in 0..tile.steps {
                let values = _mm_loadu_si128(tile.pointer.add(step * tile.stride).cast());
                let zeros = _mm_movemask_epi8(_mm_cmpeq_epi8(values, _mm_setzero_si128())) as u32;
                let truth = !zeros & valid;
                accumulated = if tile.every {
                    accumulated & truth
                } else {
                    accumulated | truth
                };
                if decided(tile, accumulated, valid) {
                    break;
                }
            }
        }
    }

    accumulated
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// Every tile vector is readable and AVX2 is host-available.
unsafe fn scan_avx2(tile: TruthTile) -> u32 {
    let valid = full_mask(if tile.float { 8 } else { 32 });
    let mut accumulated = if tile.every { valid } else { 0 };

    // SAFETY: each loop iteration loads a complete vector within the caller's tile.
    unsafe {
        if tile.float {
            for step in 0..tile.steps {
                let values = _mm256_loadu_ps(tile.pointer.add(step * tile.stride).cast());
                let zeros =
                    _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(values, _mm256_setzero_ps()))
                        as u32;
                let truth = !zeros & valid;
                accumulated = if tile.every {
                    accumulated & truth
                } else {
                    accumulated | truth
                };
                if decided(tile, accumulated, valid) {
                    break;
                }
            }
        } else {
            for step in 0..tile.steps {
                let values = _mm256_loadu_si256(tile.pointer.add(step * tile.stride).cast());
                let zeros =
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(values, _mm256_setzero_si256())) as u32;
                let truth = !zeros & valid;
                accumulated = if tile.every {
                    accumulated & truth
                } else {
                    accumulated | truth
                };
                if decided(tile, accumulated, valid) {
                    break;
                }
            }
        }
    }

    accumulated
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn decided(tile: TruthTile, accumulated: u32, valid: u32) -> bool {
    if tile.independent {
        if tile.every {
            accumulated == 0
        } else {
            accumulated == valid
        }
    } else if tile.every {
        accumulated != valid
    } else {
        accumulated != 0
    }
}
