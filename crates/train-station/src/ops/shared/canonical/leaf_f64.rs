//! F64 leaf blocks for the canonical sum: `W = 32` lanes, `B = 512` elements.
//!
//! Lane `j` of a block owns the elements `i ≡ j (mod 32)`. SSE2 holds the 32 lanes
//! in 16 registers of 2, AVX2 in 8 of 4 and AVX-512 in 4 of 8, so every ISA adds
//! the same values in the same order and the lane fold is the shared binary tree.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::canonical::{BLOCK_F64, LANES_F64, fold_lanes_f64};
use crate::ops::shared::canonical::{LeafKind, scalar_block_f64};

/// Contiguous logical index `i` lives at `ptr.add(i)`.
pub(crate) struct ContiguousLeafF64 {
    pub ptr: *const f64,
    pub count: usize,
    pub block: usize,
    pub kind: LeafKind,
}

pub(crate) fn contiguous_block_f64(leaf: ContiguousLeafF64) -> f64 {
    let ContiguousLeafF64 {
        ptr,
        count,
        block,
        kind,
    } = leaf;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let features = crate::ops::shared::simd::CpuFeatures::detect();
        match kind {
            LeafKind::Sse if features.sse2() => {
                #[cfg(test)]
                super::note_executed_leaf(LeafKind::Sse);
                // SAFETY: runtime sse2 check; `ptr` covers `count` initialized f64.
                return unsafe { sse_block(ptr, count, block) };
            }
            LeafKind::Avx2 if features.avx2() => {
                #[cfg(test)]
                super::note_executed_leaf(LeafKind::Avx2);
                // SAFETY: runtime avx2 check; `ptr` covers `count` initialized f64.
                return unsafe { avx2_block(ptr, count, block) };
            }
            LeafKind::Avx512 if features.avx512f() => {
                #[cfg(test)]
                super::note_executed_leaf(LeafKind::Avx512);
                // SAFETY: runtime avx512f check; `ptr` covers `count` initialized f64.
                return unsafe { avx512_block(ptr, count, block) };
            }
            _ => {}
        }
    }

    let _ = kind;
    scalar_block_f64(ptr, count, block)
}

/// # Safety
/// `sse2` is enabled. `ptr` covers `n` initialized f64 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse_block(ptr: *const f64, n: usize, block: usize) -> f64 {
    let mut acc = [arch::_mm_setzero_pd(); 16];
    let start = block * BLOCK_F64;
    let limit = n.min(start + BLOCK_F64);
    let mut cursor = start;

    while cursor + LANES_F64 <= limit {
        for (reg, lane) in acc.iter_mut().enumerate() {
            // SAFETY: the 2-wide load stays inside the initialized span.
            unsafe {
                let loaded = arch::_mm_loadu_pd(ptr.add(cursor + reg * 2));
                *lane = arch::_mm_add_pd(*lane, loaded);
            }
        }
        cursor += LANES_F64;
    }

    let mut lanes = [0.0f64; LANES_F64];
    for (reg, lane) in acc.iter().enumerate() {
        // SAFETY: the lane array holds exactly 16 SSE registers.
        unsafe { arch::_mm_storeu_pd(lanes.as_mut_ptr().add(reg * 2), *lane) };
    }

    tail(ptr, (start, cursor, limit), &mut lanes);
    fold_lanes_f64(&mut lanes)
}

/// # Safety
/// `avx2` is enabled. `ptr` covers `n` initialized f64 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_block(ptr: *const f64, n: usize, block: usize) -> f64 {
    let mut acc = [arch::_mm256_setzero_pd(); 8];
    let start = block * BLOCK_F64;
    let limit = n.min(start + BLOCK_F64);
    let mut cursor = start;

    while cursor + LANES_F64 <= limit {
        for (reg, lane) in acc.iter_mut().enumerate() {
            // SAFETY: the 4-wide load stays inside the initialized span.
            unsafe {
                let loaded = arch::_mm256_loadu_pd(ptr.add(cursor + reg * 4));
                *lane = arch::_mm256_add_pd(*lane, loaded);
            }
        }
        cursor += LANES_F64;
    }

    let mut lanes = [0.0f64; LANES_F64];
    for (reg, lane) in acc.iter().enumerate() {
        // SAFETY: the lane array holds exactly 8 AVX2 registers.
        unsafe { arch::_mm256_storeu_pd(lanes.as_mut_ptr().add(reg * 4), *lane) };
    }

    tail(ptr, (start, cursor, limit), &mut lanes);
    fold_lanes_f64(&mut lanes)
}

/// # Safety
/// `avx512f` is enabled. `ptr` covers `n` initialized f64 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_block(ptr: *const f64, n: usize, block: usize) -> f64 {
    let mut acc = [arch::_mm512_setzero_pd(); 4];
    let start = block * BLOCK_F64;
    let limit = n.min(start + BLOCK_F64);
    let mut cursor = start;

    while cursor + LANES_F64 <= limit {
        for (reg, lane) in acc.iter_mut().enumerate() {
            // SAFETY: the 8-wide load stays inside the initialized span.
            unsafe {
                let loaded = arch::_mm512_loadu_pd(ptr.add(cursor + reg * 8));
                *lane = arch::_mm512_add_pd(*lane, loaded);
            }
        }
        cursor += LANES_F64;
    }

    let mut lanes = [0.0f64; LANES_F64];
    for (reg, lane) in acc.iter().enumerate() {
        // SAFETY: the lane array holds exactly 4 AVX-512 registers.
        unsafe { arch::_mm512_storeu_pd(lanes.as_mut_ptr().add(reg * 8), *lane) };
    }

    tail(ptr, (start, cursor, limit), &mut lanes);
    fold_lanes_f64(&mut lanes)
}

/// Fewer than 32 trailing elements: the lane that owns each index adds it, as the scalar leaf does.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn tail(ptr: *const f64, span: (usize, usize, usize), lanes: &mut [f64; LANES_F64]) {
    let (start, mut cursor, limit) = span;
    while cursor < limit {
        // SAFETY: `cursor < n` because `limit` is clamped to `n`.
        let value = unsafe { ptr.add(cursor).read() };
        lanes[(cursor - start) % LANES_F64] += value;
        cursor += 1;
    }
}
