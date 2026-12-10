//! x86 leaf blocks for the canonical sum. Same lane fold as the scalar leaf.

use crate::ops::shared::arch;
use crate::ops::shared::canonical::{BLOCK, LANES, fold_lanes};

/// # Safety
/// `sse2` is enabled. `ptr` covers `n` initialized f32 values.
#[target_feature(enable = "sse2")]
pub(in crate::ops::shared) unsafe fn sse_block(ptr: *const f32, n: usize, block: usize) -> f32 {
    let mut acc = [arch::_mm_setzero_ps(); 16];
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);
    let mut cursor = start;

    while cursor + LANES <= limit {
        for (reg, lane) in acc.iter_mut().enumerate() {
            // SAFETY: the 4-wide load stays inside the initialized span.
            unsafe {
                let loaded = arch::_mm_loadu_ps(ptr.add(cursor + reg * 4));
                *lane = arch::_mm_add_ps(*lane, loaded);
            }
        }
        cursor += LANES;
    }

    let mut lanes = [0.0f32; LANES];
    for (reg, lane) in acc.iter().enumerate() {
        // SAFETY: the lane array holds exactly 16 SSE registers.
        unsafe { arch::_mm_storeu_ps(lanes.as_mut_ptr().add(reg * 4), *lane) };
    }

    tail(
        LeafTail {
            ptr,
            start,
            cursor,
            limit,
        },
        &mut lanes,
    );

    fold_lanes(&mut lanes)
}

/// # Safety
/// `avx2` is enabled. `ptr` covers `n` initialized f32 values.
#[target_feature(enable = "avx2")]
pub(in crate::ops::shared) unsafe fn avx2_block(ptr: *const f32, n: usize, block: usize) -> f32 {
    let mut acc = [arch::_mm256_setzero_ps(); 8];
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);
    let mut cursor = start;

    while cursor + LANES <= limit {
        for (reg, lane) in acc.iter_mut().enumerate() {
            // SAFETY: the 8-wide load stays inside the initialized span.
            unsafe {
                let loaded = arch::_mm256_loadu_ps(ptr.add(cursor + reg * 8));
                *lane = arch::_mm256_add_ps(*lane, loaded);
            }
        }
        cursor += LANES;
    }

    let mut lanes = [0.0f32; LANES];
    for (reg, lane) in acc.iter().enumerate() {
        // SAFETY: the lane array holds exactly 8 AVX2 registers.
        unsafe { arch::_mm256_storeu_ps(lanes.as_mut_ptr().add(reg * 8), *lane) };
    }

    tail(
        LeafTail {
            ptr,
            start,
            cursor,
            limit,
        },
        &mut lanes,
    );

    fold_lanes(&mut lanes)
}

/// # Safety
/// `avx512f` is enabled. `ptr` covers `n` initialized f32 values.
#[target_feature(enable = "avx512f")]
pub(in crate::ops::shared) unsafe fn avx512_block(ptr: *const f32, n: usize, block: usize) -> f32 {
    let mut acc = [arch::_mm512_setzero_ps(); 4];
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);
    let mut cursor = start;

    while cursor + LANES <= limit {
        for (reg, lane) in acc.iter_mut().enumerate() {
            // SAFETY: the 16-wide load stays inside the initialized span.
            unsafe {
                let loaded = arch::_mm512_loadu_ps(ptr.add(cursor + reg * 16));
                *lane = arch::_mm512_add_ps(*lane, loaded);
            }
        }
        cursor += LANES;
    }

    let mut lanes = [0.0f32; LANES];
    for (reg, lane) in acc.iter().enumerate() {
        // SAFETY: the lane array holds exactly 4 AVX-512 registers.
        unsafe { arch::_mm512_storeu_ps(lanes.as_mut_ptr().add(reg * 16), *lane) };
    }

    tail(
        LeafTail {
            ptr,
            start,
            cursor,
            limit,
        },
        &mut lanes,
    );

    fold_lanes(&mut lanes)
}

struct LeafTail {
    ptr: *const f32,
    start: usize,
    cursor: usize,
    limit: usize,
}

fn tail(mut leaf: LeafTail, lanes: &mut [f32; LANES]) {
    let LeafTail {
        ptr,
        start,
        cursor,
        limit,
    } = &mut leaf;

    while *cursor < *limit {
        // SAFETY: `cursor < n` because `limit` is clamped to `n`.
        let value = unsafe { (*ptr).add(*cursor).read() };
        lanes[(*cursor - *start) % LANES] += value;
        *cursor += 1;
    }
}
