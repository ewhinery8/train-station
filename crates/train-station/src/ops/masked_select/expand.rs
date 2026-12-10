//! Mask-ordered scatter of a compact cotangent. Misses store positive-zero bits.

use crate::ops::shared::arch::{
    _mm_cmpeq_epi8, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_movemask_epi8,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_storel_epi64, _mm_storeu_si128, _mm256_loadu_si256,
    _mm256_permutevar8x32_epi32, _mm256_setzero_si256, _mm256_storeu_si256,
};

/// Mask-ordered scatter inputs. `source` is the compact cotangent.
#[derive(Clone, Copy)]
pub(super) struct Expand {
    pub(super) mask: *const u8,
    pub(super) source: *const u8,
    pub(super) output: *mut u8,
    pub(super) width: usize,
}

// Unselected bytes are `0x80`, which `pshufb` turns into zeros.
const BYTE_EXPAND: [[[u8; 16]; 256]; 2] = {
    let mut table = [[[0x80; 16]; 256]; 2];
    let mut width = 1usize;
    while width <= 2 {
        let mut mask = 0usize;
        while mask < 256 {
            let mut lane = 0usize;
            let mut next = 0usize;
            while lane < 8 {
                if mask & (1 << lane) != 0 {
                    let mut byte = 0usize;
                    while byte < width {
                        table[width - 1][mask][lane * width + byte] = (next * width + byte) as u8;
                        byte += 1;
                    }
                    next += 1;
                }
                lane += 1;
            }
            mask += 1;
        }
        width += 1;
    }
    table
};

// Dword sources. Unselected lanes read a trailing zero dword, which exists whenever
// the group is not entirely selected.
const DWORD_EXPAND4: [[i32; 8]; 256] = {
    let mut table = [[7; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut lane = 0usize;
        let mut next = 0i32;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                table[mask][lane] = next;
                next += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

const DWORD_EXPAND8: [[i32; 8]; 16] = {
    let mut table = [[0; 8]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut lane = 0usize;
        let mut next = 0i32;
        while lane < 4 {
            if mask & (1 << lane) != 0 {
                table[mask][2 * lane] = 2 * next;
                table[mask][2 * lane + 1] = 2 * next + 1;
                next += 1;
            } else {
                table[mask][2 * lane] = 6;
                table[mask][2 * lane + 1] = 7;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

const DWORD_EXPAND16: [[i32; 8]; 4] = {
    let mut table = [[0; 8]; 4];
    let mut mask = 0usize;
    while mask < 4 {
        let mut lane = 0usize;
        let mut next = 0i32;
        while lane < 2 {
            let mut dword = 0i32;
            let base = if mask & (1 << lane) != 0 {
                let source = 4 * next;
                next += 1;
                source
            } else {
                4
            };
            while dword < 4 {
                table[mask][4 * lane + dword as usize] = base + dword;
                dword += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

/// Scatters compact `source` elements into mask order, zeroing the misses.
///
/// Returns positions consumed and slots filled. A group whose selected count would
/// exceed `quota` is left untouched. Widths 1 and 2 stay in 128-bit `pshufb` groups
/// because `vpshufb` does not cross a 128-bit lane.
///
/// # Safety
/// AVX2 is available. `mask` addresses `len` initialized bytes. `source` addresses
/// `quota` initialized elements. `output` addresses `len` exclusive elements.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn expand(buffers: Expand, quota: usize, len: usize) -> (usize, usize) {
    // SAFETY: the caller proved AVX2 and the spans. Width is a built-in encoding.
    unsafe {
        match buffers.width {
            1 => expand_bytes::<1>(buffers, quota, len),
            2 => expand_bytes::<2>(buffers, quota, len),
            4 => expand_dwords::<4>(buffers, quota, len),
            8 => expand_dwords::<8>(buffers, quota, len),
            16 => expand_dwords::<16>(buffers, quota, len),
            _ => unreachable!("built-in element width"),
        }
    }
}

/// # Safety
/// As [`expand`], with `WIDTH` of 1 or 2.
#[target_feature(enable = "avx2")]
unsafe fn expand_bytes<const WIDTH: usize>(
    buffers: Expand,
    quota: usize,
    len: usize,
) -> (usize, usize) {
    const LANES: usize = 8;
    let mut used = 0usize;
    let mut filled = 0usize;

    // SAFETY: each group is inside the run. Only `count` source bytes are read.
    unsafe {
        while used + LANES <= len && filled < quota {
            let selected = mask_bits(buffers.mask.add(used), LANES);
            let count = selected.count_ones() as usize;
            if count > quota - filled {
                break;
            }

            let output = buffers.output.add(used * WIDTH);
            if count == 0 {
                if WIDTH == 1 {
                    _mm_storel_epi64(output.cast(), _mm_setzero_si128());
                } else {
                    _mm_storeu_si128(output.cast(), _mm_setzero_si128());
                }
            } else {
                let mut packed = [0u8; 16];
                std::ptr::copy_nonoverlapping(
                    buffers.source.add(filled * WIDTH),
                    packed.as_mut_ptr(),
                    count * WIDTH,
                );
                let values = _mm_loadu_si128(packed.as_ptr().cast());
                let shuffle = _mm_loadu_si128(BYTE_EXPAND[WIDTH - 1][selected].as_ptr().cast());
                let expanded = _mm_shuffle_epi8(values, shuffle);
                if WIDTH == 1 {
                    _mm_storel_epi64(output.cast(), expanded);
                } else {
                    _mm_storeu_si128(output.cast(), expanded);
                }
            }

            filled += count;
            used += LANES;
        }
    }

    (used, filled)
}

/// # Safety
/// As [`expand`], with `WIDTH` of 4, 8, or 16.
#[target_feature(enable = "avx2")]
unsafe fn expand_dwords<const WIDTH: usize>(
    buffers: Expand,
    quota: usize,
    len: usize,
) -> (usize, usize) {
    let lanes = 32 / WIDTH;
    let mut used = 0usize;
    let mut filled = 0usize;

    // SAFETY: each 32-byte group is inside the run. Unused source dwords stay zero,
    // so an unselected lane's permute index does not read another element.
    unsafe {
        while used + lanes <= len && filled < quota {
            let selected = mask_bits(buffers.mask.add(used), lanes);
            let count = selected.count_ones() as usize;
            if count > quota - filled {
                break;
            }

            let output = buffers.output.add(used * WIDTH);
            if count == 0 {
                _mm256_storeu_si256(output.cast(), _mm256_setzero_si256());
            } else {
                let mut packed = [0u8; 32];
                std::ptr::copy_nonoverlapping(
                    buffers.source.add(filled * WIDTH),
                    packed.as_mut_ptr(),
                    count * WIDTH,
                );
                let values = _mm256_loadu_si256(packed.as_ptr().cast());
                let indices = dword_indices::<WIDTH>(selected);
                let shuffle = _mm256_loadu_si256(indices.as_ptr().cast());
                let expanded = _mm256_permutevar8x32_epi32(values, shuffle);
                _mm256_storeu_si256(output.cast(), expanded);
            }

            filled += count;
            used += lanes;
        }
    }

    (used, filled)
}

/// # Safety
/// AVX2 is available and `mask` addresses `lanes` initialized bytes (`lanes` is 2, 4, or 8).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mask_bits(mask: *const u8, lanes: usize) -> usize {
    // SAFETY: the load width is the lane count, which the caller proved is initialized.
    let bytes = unsafe {
        match lanes {
            8 => _mm_loadl_epi64(mask.cast()),
            4 => _mm_cvtsi32_si128(mask.cast::<i32>().read_unaligned()),
            _ => _mm_cvtsi32_si128(i32::from(mask.cast::<u16>().read_unaligned())),
        }
    };
    (!_mm_movemask_epi8(_mm_cmpeq_epi8(bytes, _mm_setzero_si128())) as usize) & ((1 << lanes) - 1)
}

#[inline(always)]
fn dword_indices<const WIDTH: usize>(selected: usize) -> [i32; 8] {
    match WIDTH {
        4 => DWORD_EXPAND4[selected],
        8 => DWORD_EXPAND8[selected],
        _ => DWORD_EXPAND16[selected],
    }
}
