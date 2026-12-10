//! F32 comparison tiles shared by value and index reductions.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _CMP_GT_OQ, _CMP_LT_OQ, _CMP_ORD_Q, _CMP_UNORD_Q, _mm_add_epi32, _mm_and_ps, _mm_andnot_ps,
    _mm_castps_si128, _mm_castsi128_ps, _mm_cmpgt_ps, _mm_cmplt_ps, _mm_cmpord_ps, _mm_cmpunord_ps,
    _mm_loadu_ps, _mm_or_ps, _mm_set1_epi32, _mm_setr_epi32, _mm_setzero_si128, _mm_storeu_ps,
    _mm_storeu_si128, _mm256_add_epi32, _mm256_and_ps, _mm256_andnot_ps, _mm256_castps_si256,
    _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_or_ps, _mm256_set1_epi32,
    _mm256_setr_epi32, _mm256_setzero_si256, _mm256_storeu_ps, _mm256_storeu_si256,
};

use crate::ops::shared::reduction::{Winner, better};
use crate::ops::shared::simd::Isa;

#[inline]
pub(crate) fn lane_width(isa: Option<Isa>) -> usize {
    if !cfg!(target_arch = "x86_64") {
        return 1;
    }
    match isa {
        Some(Isa::Sse) => 4,
        Some(Isa::Avx2) => 8,
        _ => 1,
    }
}

pub(crate) fn scan_packed(values: &[f32], minimum: bool, isa: Option<Isa>) -> Winner {
    let width = lane_width(isa);
    let mut best = Winner {
        bits: values[0].to_bits(),
        index: 0,
    };
    let mut end = 1;

    if width > 1 && values.len() >= width && values.len() <= u32::MAX as usize {
        end = values.len() / width * width;
        let tile = FloatTile {
            pointer: values.as_ptr(),
            stride: width,
            steps: end / width,
            independent: false,
        };
        // SAFETY: the slice contains every full vector; the kernel's supports gate proved ISA.
        let lanes = unsafe { compare_tile(tile, minimum, isa) };
        best = lanes[0];
        for &lane in &lanes[1..width] {
            best = better(minimum, best, lane);
        }
    }

    for (index, value) in values.iter().enumerate().skip(end) {
        best = better(
            minimum,
            best,
            Winner {
                bits: value.to_bits(),
                index,
            },
        );
    }

    best
}

/// Compare adjacent independent rows, each with `extent` elements `stride` apart.
///
/// # Safety
/// The source contains a full ISA-width vector at every step. The ISA is host-available,
/// `extent` is nonzero and fits u32, and the source lease remains live through this call.
pub(crate) unsafe fn scan_independent(
    pointer: *const f32,
    shape: (usize, usize),
    mode: (bool, Option<Isa>),
) -> [Winner; 8] {
    let (extent, stride) = shape;
    let tile = FloatTile {
        pointer,
        stride,
        steps: extent,
        independent: true,
    };

    // SAFETY: the caller established the tile's bounds and ISA.
    unsafe { compare_tile(tile, mode.0, mode.1) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct FloatTile {
    pointer: *const f32,
    stride: usize,
    steps: usize,
    independent: bool,
}

/// # Safety
/// Every tile vector is initialized and in bounds; the selected ISA is host-available.
unsafe fn compare_tile(tile: FloatTile, minimum: bool, isa: Option<Isa>) -> [Winner; 8] {
    #[cfg(target_arch = "x86_64")]
    match isa {
        Some(Isa::Sse) => {
            // SAFETY: the caller established SSE2 and the complete tile bounds.
            return unsafe { compare_sse(tile, minimum) };
        }
        Some(Isa::Avx2) => {
            // SAFETY: the caller established AVX2 and the complete tile bounds.
            return unsafe { compare_avx2(tile, minimum) };
        }
        _ => {}
    }

    let _ = (
        tile.pointer,
        tile.stride,
        tile.steps,
        tile.independent,
        minimum,
        isa,
    );
    unreachable!("only SSE2 and AVX2 have comparison tiles")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
/// Every tile vector is initialized and in bounds; SSE2 is host-available.
unsafe fn compare_sse(tile: FloatTile, minimum: bool) -> [Winner; 8] {
    // SAFETY: tile bounds include the first vector and each stride-separated subsequent vector.
    unsafe {
        let mut best = _mm_loadu_ps(tile.pointer);
        let mut indices = if tile.independent {
            _mm_setzero_si128()
        } else {
            _mm_setr_epi32(0, 1, 2, 3)
        };
        let increment = _mm_set1_epi32(if tile.independent { 1 } else { 4 });
        let mut next_indices = indices;

        for step in 1..tile.steps {
            next_indices = _mm_add_epi32(next_indices, increment);
            let next = _mm_loadu_ps(tile.pointer.add(step * tile.stride));
            let ordered_better = if minimum {
                _mm_cmplt_ps(next, best)
            } else {
                _mm_cmpgt_ps(next, best)
            };
            let first_nan = _mm_and_ps(_mm_cmpunord_ps(next, next), _mm_cmpord_ps(best, best));
            let replace = _mm_or_ps(ordered_better, first_nan);
            best = _mm_or_ps(_mm_and_ps(replace, next), _mm_andnot_ps(replace, best));
            indices = _mm_castps_si128(_mm_or_ps(
                _mm_and_ps(replace, _mm_castsi128_ps(next_indices)),
                _mm_andnot_ps(replace, _mm_castsi128_ps(indices)),
            ));
        }

        let mut values = [0.0f32; 4];
        let mut positions = [0u32; 4];
        _mm_storeu_ps(values.as_mut_ptr(), best);
        _mm_storeu_si128(positions.as_mut_ptr().cast(), indices);
        let mut winners = [Winner { bits: 0, index: 0 }; 8];
        for ((winner, value), position) in winners.iter_mut().zip(values).zip(positions) {
            *winner = Winner {
                bits: value.to_bits(),
                index: position as usize,
            };
        }

        winners
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// Every tile vector is initialized and in bounds; AVX2 is host-available.
unsafe fn compare_avx2(tile: FloatTile, minimum: bool) -> [Winner; 8] {
    // SAFETY: tile bounds include the first vector and each stride-separated subsequent vector.
    unsafe {
        let mut best = _mm256_loadu_ps(tile.pointer);
        let mut indices = if tile.independent {
            _mm256_setzero_si256()
        } else {
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)
        };
        let increment = _mm256_set1_epi32(if tile.independent { 1 } else { 8 });
        let mut next_indices = indices;

        for step in 1..tile.steps {
            next_indices = _mm256_add_epi32(next_indices, increment);
            let next = _mm256_loadu_ps(tile.pointer.add(step * tile.stride));
            let ordered_better = if minimum {
                _mm256_cmp_ps::<_CMP_LT_OQ>(next, best)
            } else {
                _mm256_cmp_ps::<_CMP_GT_OQ>(next, best)
            };
            let first_nan = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_UNORD_Q>(next, next),
                _mm256_cmp_ps::<_CMP_ORD_Q>(best, best),
            );
            let replace = _mm256_or_ps(ordered_better, first_nan);
            best = _mm256_or_ps(
                _mm256_and_ps(replace, next),
                _mm256_andnot_ps(replace, best),
            );
            indices = _mm256_castps_si256(_mm256_or_ps(
                _mm256_and_ps(replace, _mm256_castsi256_ps(next_indices)),
                _mm256_andnot_ps(replace, _mm256_castsi256_ps(indices)),
            ));
        }

        let mut values = [0.0f32; 8];
        let mut positions = [0u32; 8];
        _mm256_storeu_ps(values.as_mut_ptr(), best);
        _mm256_storeu_si256(positions.as_mut_ptr().cast(), indices);
        let mut winners = [Winner { bits: 0, index: 0 }; 8];
        for ((winner, value), position) in winners.iter_mut().zip(values).zip(positions) {
            *winner = Winner {
                bits: value.to_bits(),
                index: position as usize,
            };
        }

        winners
    }
}

#[cfg(test)]
mod tests;
