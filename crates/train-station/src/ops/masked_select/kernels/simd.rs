//! AVX2 shuffle compaction. Stores never extend beyond a block's output quota.

#[cfg(test)]
std::thread_local! {
    static EXECUTED_COMPACTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::ops::masked_select) fn take_executed_compactions() -> usize {
    EXECUTED_COMPACTIONS.with(|count| count.replace(0))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::masked_select::kernels::cpu::Operands;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch::{
    _mm_cmpeq_epi8, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_movemask_epi8,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_storeu_si128, _mm256_cmpgt_epi32, _mm256_loadu_si256,
    _mm256_maskstore_epi32, _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_setr_epi32,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::index_lines::Run;

// One eight-lane table also serves wider elements by selecting their dwords together.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const PERMUTE: [[i32; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut lane = 0;
        let mut next = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                table[mask][next] = lane;
                next += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const BYTE_SHUFFLE: [[[u8; 16]; 256]; 2] = {
    let mut table = [[[0x80; 16]; 256]; 2];
    let mut width = 1;
    while width <= 2 {
        let mut mask = 0;
        while mask < 256 {
            let mut lane = 0;
            let mut next = 0;
            while lane < 8 {
                if mask & (1 << lane) != 0 {
                    let mut byte = 0;
                    while byte < width {
                        table[width - 1][mask][next] = (lane * width + byte) as u8;
                        next += 1;
                        byte += 1;
                    }
                }
                lane += 1;
            }
            mask += 1;
        }
        width += 1;
    }
    table
};

/// Returns the positions consumed and slots filled, leaving a scalar tail.
///
/// # Safety
/// AVX2 is available. The run addresses initialized unit-stride mask/source
/// elements, and `base..base + quota` is exclusively writable output.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(in crate::ops::masked_select) unsafe fn compact(
    slots: (Operands, usize),
    run: &Run<2>,
    fill: (usize, usize),
) -> (usize, usize) {
    #[cfg(test)]
    EXECUTED_COMPACTIONS.with(|count| count.set(count.get() + 1));
    // SAFETY: the width is the validated encoding of the source and output.
    unsafe {
        match slots.0.width {
            1 => compact_width::<1>(slots, run, fill),
            2 => compact_width::<2>(slots, run, fill),
            4 => compact_width::<4>(slots, run, fill),
            8 => compact_width::<8>(slots, run, fill),
            16 => compact_width::<16>(slots, run, fill),
            _ => unreachable!("built-in element width"),
        }
    }
}

/// # Safety
/// As [`compact`], with `WIDTH` matching the encoding.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn compact_width<const WIDTH: usize>(
    (operands, base): (Operands, usize),
    run: &Run<2>,
    (mut filled, quota): (usize, usize),
) -> (usize, usize) {
    let lanes = if WIDTH < 4 { 8 } else { 32 / WIDTH };
    let mut used = 0;

    // SAFETY: all vector loads cover complete groups inside the run. The
    // selected count is checked before storing, including for a stale mask.
    unsafe {
        let mask = operands.mask.offset(run.offsets[0]);
        let source = operands.source.offset(run.offsets[1]);

        while used + lanes <= run.len && filled < quota {
            let bytes = match lanes {
                8 => _mm_loadl_epi64(mask.add(used).cast()),
                4 => _mm_cvtsi32_si128(mask.add(used).cast::<i32>().read_unaligned()),
                2 => _mm_cvtsi32_si128(i32::from(mask.add(used).cast::<u16>().read_unaligned())),
                _ => unreachable!("two, four or eight mask bytes"),
            };
            let selected = (!_mm_movemask_epi8(_mm_cmpeq_epi8(bytes, _mm_setzero_si128()))
                as usize)
                & ((1 << lanes) - 1);
            let count = selected.count_ones() as usize;

            if count > quota - filled {
                break;
            }

            if count != 0 {
                let input = source.add(used * WIDTH);
                let output = operands.output.add((base + filled) * WIDTH);
                if WIDTH < 4 {
                    let values = if WIDTH == 1 {
                        _mm_loadl_epi64(input.cast())
                    } else {
                        _mm_loadu_si128(input.cast())
                    };
                    let shuffle =
                        _mm_loadu_si128(BYTE_SHUFFLE[WIDTH - 1][selected].as_ptr().cast());
                    let packed = _mm_shuffle_epi8(values, shuffle);
                    let mut bytes = [0u8; 16];
                    _mm_storeu_si128(bytes.as_mut_ptr().cast(), packed);
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), output, count * WIDTH);
                } else {
                    let mut dwords = 0;
                    for lane in 0..lanes {
                        if selected & (1 << lane) != 0 {
                            dwords |= ((1 << (WIDTH / 4)) - 1) << (lane * (WIDTH / 4));
                        }
                    }
                    let shuffle = _mm256_loadu_si256(PERMUTE[dwords].as_ptr().cast());
                    let values = _mm256_loadu_si256(input.cast());
                    let packed = _mm256_permutevar8x32_epi32(values, shuffle);
                    let store = _mm256_cmpgt_epi32(
                        _mm256_set1_epi32((count * WIDTH / 4) as i32),
                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    );
                    _mm256_maskstore_epi32(output.cast(), store, packed);
                }

                filled += count;
            }
            used += lanes;
        }
    }

    (used, filled)
}
