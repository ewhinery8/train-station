//! Packed native-width comparisons preserve stored bits and strict first-winner masks.

use std::arch::x86_64::{
    _mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi8, _mm_cmpgt_epi16, _mm_cmpgt_epi32,
    _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm_set1_epi16,
    _mm_set1_epi32, _mm_storeu_si128, _mm_xor_si128, _mm256_and_si256, _mm256_andnot_si256,
    _mm256_cmpgt_epi8, _mm256_cmpgt_epi16, _mm256_cmpgt_epi32, _mm256_cmpgt_epi64,
    _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_storeu_si256, _mm256_xor_si256,
};

use crate::ops::shared::int::vector::greater_sse64;

pub(in crate::ops::min) trait NativeInteger: Copy + Ord {
    const SIGNED: bool;
}

macro_rules! encodings {
    ($signed:literal; $($element:ty),* $(,)?) => {$(
        impl NativeInteger for $element {
            const SIGNED: bool = $signed;
        }
    )*};
}
encodings!(true; i8, i16, i32, i64);
encodings!(false; u8, u16, u32, u64);

/// # Safety
/// SSE2 is available; all pointers cover 16 initialized bytes and output is exclusive.
#[inline(always)]
pub(in crate::ops::min) unsafe fn select_sse<E: NativeInteger>(
    (best, next): (*const E, *const E),
    output: *mut E,
    minimum: bool,
) -> u32 {
    // SAFETY: caller supplies complete initialized registers and an exclusive destination.
    unsafe {
        let best = _mm_loadu_si128(best.cast());
        let next = _mm_loadu_si128(next.cast());
        let (left, right) = if minimum { (best, next) } else { (next, best) };

        let mask = match size_of::<E>() {
            1 => {
                let bias = _mm_set1_epi8(if E::SIGNED { 0 } else { i8::MIN });
                _mm_cmpgt_epi8(_mm_xor_si128(left, bias), _mm_xor_si128(right, bias))
            }
            2 => {
                let bias = _mm_set1_epi16(if E::SIGNED { 0 } else { i16::MIN });
                _mm_cmpgt_epi16(_mm_xor_si128(left, bias), _mm_xor_si128(right, bias))
            }
            4 => {
                let bias = _mm_set1_epi32(if E::SIGNED { 0 } else { i32::MIN });
                _mm_cmpgt_epi32(_mm_xor_si128(left, bias), _mm_xor_si128(right, bias))
            }
            _ => greater_sse64(left, right, E::SIGNED),
        };

        let chosen = _mm_or_si128(_mm_and_si128(mask, next), _mm_andnot_si128(mask, best));
        _mm_storeu_si128(output.cast(), chosen);

        _mm_movemask_epi8(mask) as u32
    }
}

/// # Safety
/// AVX2 is available; all pointers cover 32 initialized bytes and output is exclusive.
#[inline(always)]
pub(in crate::ops::min) unsafe fn select_avx2<E: NativeInteger>(
    (best, next): (*const E, *const E),
    output: *mut E,
    minimum: bool,
) -> u32 {
    // SAFETY: caller supplies complete initialized registers and an exclusive destination.
    unsafe {
        let best = _mm256_loadu_si256(best.cast());
        let next = _mm256_loadu_si256(next.cast());
        let (left, right) = if minimum { (best, next) } else { (next, best) };

        let mask = match size_of::<E>() {
            1 => {
                let bias = _mm256_set1_epi8(if E::SIGNED { 0 } else { i8::MIN });
                _mm256_cmpgt_epi8(_mm256_xor_si256(left, bias), _mm256_xor_si256(right, bias))
            }
            2 => {
                let bias = _mm256_set1_epi16(if E::SIGNED { 0 } else { i16::MIN });
                _mm256_cmpgt_epi16(_mm256_xor_si256(left, bias), _mm256_xor_si256(right, bias))
            }
            4 => {
                let bias = _mm256_set1_epi32(if E::SIGNED { 0 } else { i32::MIN });
                _mm256_cmpgt_epi32(_mm256_xor_si256(left, bias), _mm256_xor_si256(right, bias))
            }
            _ => {
                let bias = _mm256_set1_epi64x(if E::SIGNED { 0 } else { i64::MIN });
                _mm256_cmpgt_epi64(_mm256_xor_si256(left, bias), _mm256_xor_si256(right, bias))
            }
        };

        let chosen = _mm256_or_si256(
            _mm256_and_si256(mask, next),
            _mm256_andnot_si256(mask, best),
        );
        _mm256_storeu_si256(output.cast(), chosen);

        _mm256_movemask_epi8(mask) as u32
    }
}
