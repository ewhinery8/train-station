//! Bit-preserving SSE2 and AVX2 blends over contiguous target runs.

#![cfg(any(target_arch = "x86", target_arch = "x86_64"))]

use crate::ops::masked_fill::kernels::cpu::FillOperands;
use crate::ops::shared::arch::{
    __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cvtsi32_si128, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_or_si128, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32,
    _mm_setzero_si128, _mm_storeu_si128, _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm256_blendv_epi8, _mm256_broadcastsi128_si256, _mm256_cmpeq_epi8,
    _mm256_cvtepi8_epi16, _mm256_cvtepi8_epi32, _mm256_cvtepi8_epi64, _mm256_loadu_si256,
    _mm256_set1_epi8, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
};
use crate::ops::shared::index_lines::Run;

/// # Safety
/// The selected ISA is available, the target is unit-stride, the mask step
/// is zero or one, and the run's output is exclusively writable.
pub(in crate::ops::masked_fill) unsafe fn blend<const ISA: u8>(
    pointers: FillOperands,
    run: (&Run<2>, [isize; 2]),
    position: usize,
) -> usize {
    // SAFETY: forwarded from the caller, with the validated element width.
    unsafe {
        match pointers.width {
            1 => blend_width::<ISA, 1>(pointers, run, position),
            2 => blend_width::<ISA, 2>(pointers, run, position),
            4 => blend_width::<ISA, 4>(pointers, run, position),
            8 => blend_width::<ISA, 8>(pointers, run, position),
            16 => blend_width::<ISA, 16>(pointers, run, position),
            _ => unreachable!("built-in element width"),
        }
    }
}

/// # Safety
/// As [`blend`], with `WIDTH` matching the encoding.
#[inline]
unsafe fn blend_width<const ISA: u8, const WIDTH: usize>(
    pointers: FillOperands,
    run: (&Run<2>, [isize; 2]),
    position: usize,
) -> usize {
    // SAFETY: the caller establishes the selected ISA.
    unsafe {
        if ISA == 2 {
            blend_avx2::<WIDTH>(pointers, run, position)
        } else {
            blend_sse::<WIDTH>(pointers, run, position)
        }
    }
}

/// Reads exactly the requested number of mask bytes into the low lanes.
///
/// # Safety
/// SSE2 is available, and `mask` addresses `LANES` initialized bytes.
#[inline(always)]
unsafe fn mask_bytes<const LANES: usize>(mask: *const u8) -> __m128i {
    // SAFETY: each load uses only the declared initialized bytes.
    unsafe {
        match LANES {
            1 => _mm_cvtsi32_si128(i32::from(mask.read())),
            2 => _mm_cvtsi32_si128(i32::from(mask.cast::<u16>().read_unaligned())),
            4 => _mm_cvtsi32_si128(mask.cast::<i32>().read_unaligned()),
            8 => _mm_loadl_epi64(mask.cast()),
            16 => _mm_loadu_si128(mask.cast()),
            _ => unreachable!("one through sixteen power-of-two lanes"),
        }
    }
}

/// # Safety
/// SSE2 is available; `value` holds the initialized scalar encoding.
#[inline(always)]
unsafe fn fill_value<const WIDTH: usize>(value: &[u8; 16]) -> __m128i {
    // SAFETY: the encoding holds at least WIDTH initialized bytes, unaligned.
    unsafe {
        match WIDTH {
            1 => _mm_set1_epi8(value[0] as i8),
            2 => _mm_set1_epi16(value.as_ptr().cast::<i16>().read_unaligned()),
            4 => _mm_set1_epi32(value.as_ptr().cast::<i32>().read_unaligned()),
            8 => _mm_loadl_epi64(value.as_ptr().cast()),
            16 => _mm_loadu_si128(value.as_ptr().cast()),
            _ => unreachable!("built-in element width"),
        }
    }
}

/// # Safety
/// SSE2 is available; the low `16 / WIDTH` mask bytes are initialized.
#[inline(always)]
unsafe fn expand_sse<const WIDTH: usize>(bytes: __m128i) -> __m128i {
    // SAFETY: SSE2 is established by the calling kernel.
    unsafe {
        let mut mask = _mm_cmpeq_epi8(
            _mm_cmpeq_epi8(bytes, _mm_setzero_si128()),
            _mm_setzero_si128(),
        );

        if WIDTH >= 2 {
            mask = _mm_unpacklo_epi8(mask, mask);
        }
        if WIDTH >= 4 {
            mask = _mm_unpacklo_epi16(mask, mask);
        }
        if WIDTH >= 8 {
            mask = _mm_unpacklo_epi32(mask, mask);
        }
        if WIDTH == 16 {
            mask = _mm_unpacklo_epi64(mask, mask);
        }

        mask
    }
}

/// # Safety
/// As [`blend`], with SSE2 and matching WIDTH.
#[target_feature(enable = "sse2")]
unsafe fn blend_sse<const WIDTH: usize>(
    pointers: FillOperands,
    (run, steps): (&Run<2>, [isize; 2]),
    position: usize,
) -> usize {
    let lanes = 16 / WIDTH;
    let mut used = 0;

    // SAFETY: complete groups remain inside both inputs and this rank's output.
    unsafe {
        let target = pointers.target.offset(run.offsets[0]);
        let mask = pointers.mask.offset(run.offsets[1]);
        let output = pointers.output.add(position * WIDTH);
        let mut value = fill_value::<WIDTH>(&pointers.value);
        // The 8-byte encoding fills only the low half of the register; repeat it in the high half.
        if WIDTH == 8 {
            value = _mm_unpacklo_epi64(value, value);
        }

        while used + lanes <= run.len {
            let bytes = if steps[1] == 0 {
                _mm_set1_epi8(mask.read() as i8)
            } else {
                match WIDTH {
                    1 => mask_bytes::<16>(mask.add(used)),
                    2 => mask_bytes::<8>(mask.add(used)),
                    4 => mask_bytes::<4>(mask.add(used)),
                    8 => mask_bytes::<2>(mask.add(used)),
                    16 => mask_bytes::<1>(mask.add(used)),
                    _ => unreachable!("built-in width"),
                }
            };
            let selection = expand_sse::<WIDTH>(bytes);
            let kept = _mm_loadu_si128(target.add(used * WIDTH).cast());
            let result = _mm_or_si128(
                _mm_and_si128(selection, value),
                _mm_andnot_si128(selection, kept),
            );
            _mm_storeu_si128(output.add(used * WIDTH).cast(), result);
            used += lanes;
        }
    }

    used
}

/// # Safety
/// As [`blend`], with AVX2 and matching WIDTH.
#[target_feature(enable = "avx2")]
unsafe fn blend_avx2<const WIDTH: usize>(
    pointers: FillOperands,
    (run, steps): (&Run<2>, [isize; 2]),
    position: usize,
) -> usize {
    let lanes = 32 / WIDTH;
    let mut used = 0;

    // SAFETY: all loads and stores cover complete groups inside the run.
    unsafe {
        let target = pointers.target.offset(run.offsets[0]);
        let mask = pointers.mask.offset(run.offsets[1]);
        let output = pointers.output.add(position * WIDTH);
        let mut half = fill_value::<WIDTH>(&pointers.value);
        // The 8-byte encoding fills only the low half of the register; repeat it in the high half.
        if WIDTH == 8 {
            half = _mm_unpacklo_epi64(half, half);
        }
        let value = _mm256_broadcastsi128_si256(half);

        while used + lanes <= run.len {
            let selection = if steps[1] == 0 {
                _mm256_set1_epi8(if mask.read() == 0 { 0 } else { -1 })
            } else if WIDTH == 1 {
                let bytes = _mm256_loadu_si256(mask.add(used).cast());
                _mm256_xor_si256(
                    _mm256_cmpeq_epi8(bytes, _mm256_setzero_si256()),
                    _mm256_set1_epi8(-1),
                )
            } else {
                let bytes = match WIDTH {
                    2 => mask_bytes::<16>(mask.add(used)),
                    4 => mask_bytes::<8>(mask.add(used)),
                    8 => mask_bytes::<4>(mask.add(used)),
                    16 => mask_bytes::<2>(mask.add(used)),
                    _ => unreachable!("wide encoding"),
                };
                let selected = _mm_cmpeq_epi8(
                    _mm_cmpeq_epi8(bytes, _mm_setzero_si128()),
                    _mm_setzero_si128(),
                );
                match WIDTH {
                    2 => _mm256_cvtepi8_epi16(selected),
                    4 => _mm256_cvtepi8_epi32(selected),
                    8 => _mm256_cvtepi8_epi64(selected),
                    16 => _mm256_cvtepi8_epi64(_mm_unpacklo_epi8(selected, selected)),
                    _ => unreachable!("wide encoding"),
                }
            };

            let kept = _mm256_loadu_si256(target.add(used * WIDTH).cast());
            let result = _mm256_blendv_epi8(kept, value, selection);
            _mm256_storeu_si256(output.add(used * WIDTH).cast(), result);
            used += lanes;
        }
    }

    used
}
