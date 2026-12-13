//! Explicit SSE2 native64 clamp prefix; the scalar body owns the odd tail.

use std::arch::x86_64::{
    _mm_and_si128, _mm_andnot_si128, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi64x,
    _mm_storeu_si128,
};

use crate::ops::shared::int::engine::IntElement;
use crate::ops::shared::int::vector::greater_sse64;

/// # Safety
/// SSE2 is available, `T` has eight bytes, and the pointers cover `length` initialized
/// input elements and exclusive, nonoverlapping output slots.
#[inline(always)]
pub(in crate::ops::clamp) unsafe fn packed64<T: IntElement>(
    (input, output): (*const T, *mut T),
    bounds: (T, T),
    length: usize,
) -> usize {
    // SAFETY: each bound is an initialized native64 integer; every i64 bit pattern is valid.
    let (low, high) = unsafe {
        (
            std::ptr::from_ref(&bounds.0).cast::<i64>().read_unaligned(),
            std::ptr::from_ref(&bounds.1).cast::<i64>().read_unaligned(),
        )
    };
    let end = length / 2 * 2;

    // SAFETY: the x86-64 baseline includes SSE2. Every iteration reads and writes two
    // in-bounds elements with unaligned instructions; the caller keeps outputs disjoint.
    unsafe {
        let low = _mm_set1_epi64x(low);
        let high = _mm_set1_epi64x(high);
        for index in (0..end).step_by(2) {
            let value = _mm_loadu_si128(input.add(index).cast());
            let below = greater_sse64(low, value, T::SIGNED);
            let raised = _mm_or_si128(_mm_and_si128(below, low), _mm_andnot_si128(below, value));
            let above = greater_sse64(raised, high, T::SIGNED);
            let result = _mm_or_si128(_mm_and_si128(above, high), _mm_andnot_si128(above, raised));
            _mm_storeu_si128(output.add(index).cast(), result);
        }
    }
    end
}
