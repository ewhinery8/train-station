//! Canonical sum tree. One blocked reduction order for every caller.
//!
//! F32 uses `W = 64`, `B = 1024`; F64 uses `W = 32`, `B = 512`: the same 256-byte
//! lane row and 4096-byte block. Block sums combine as `T`: streaming with a
//! 64-slot binary counter, or the same additions on aligned power-of-two subtrees.

use std::ops::Add;

use crate::layout::Layout;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::Lanes;

/// Pointwise map inside a canonical F32 leaf. The default pack preserves scalar math.
pub(crate) trait LeafMap: Copy {
    fn scalar(self, value: f32) -> f32;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, value: L) -> L {
        let mut values = [0.0f32; 16];
        // SAFETY: the local array covers every supported lane width.
        unsafe { value.store(values.as_mut_ptr()) };

        for slot in values.iter_mut().take(L::WIDTH) {
            *slot = self.scalar(*slot);
        }

        // SAFETY: every lane of the local array is initialized.
        unsafe { L::load(values.as_ptr()) }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct IdentityLeaf;

impl LeafMap for IdentityLeaf {
    #[inline(always)]
    fn scalar(self, value: f32) -> f32 {
        value
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, value: L) -> L {
        value
    }
}

/// F32 lanes in one leaf (`256 / sizeof(f32)`).
pub(crate) const LANES: usize = 64;
/// Elements in one F32 leaf block (`16 * W`).
pub(crate) const BLOCK: usize = 16 * LANES;
/// F64 lanes in one leaf (`256 / sizeof(f64)`).
pub(crate) const LANES_F64: usize = 32;
/// Elements in one F64 leaf block (`16 * W`).
pub(crate) const BLOCK_F64: usize = 16 * LANES_F64;
pub(crate) const STACK: usize = 64;

/// A float the canonical tree can add: its additive identity.
pub(crate) trait CanonicalFloat: Copy + Add<Output = Self> {
    const ZERO: Self;
}

impl CanonicalFloat for f32 {
    const ZERO: Self = 0.0;
}

impl CanonicalFloat for f64 {
    const ZERO: Self = 0.0;
}

/// Which leaf instruction set evaluates the fixed lane assignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum LeafKind {
    Scalar,
    Sse,
    Avx2,
    Avx512,
}

impl LeafKind {
    /// Widest sum leaf in the owning runtime's effective features. No FMA is required.
    #[inline]
    pub(crate) const fn from_features(features: super::simd::CpuFeatures) -> Self {
        if features.avx512f() {
            Self::Avx512
        } else if features.avx2() {
            Self::Avx2
        } else if features.sse2() {
            Self::Sse
        } else {
            Self::Scalar
        }
    }

    /// Unrestricted host leaf for tests that compare explicitly chosen ISA bodies.
    #[cfg(test)]
    pub(crate) fn host() -> Self {
        Self::from_features(super::simd::CpuFeatures::detect())
    }
}

/// Forward F32 sum depth `21 + ceil(log2(m))` for `m >= 1`, else 0.
#[doc(hidden)]
#[inline]
pub const fn canonical_sum_depth(n: usize) -> u64 {
    if n == 0 {
        0
    } else {
        let blocks = n.div_ceil(BLOCK);
        21 + ceil_log2(blocks) as u64
    }
}

/// Forward F64 sum depth `20 + ceil(log2(m))` for `m >= 1`, else 0.
#[doc(hidden)]
#[inline]
pub const fn canonical_sum_depth_f64(n: usize) -> u64 {
    if n == 0 {
        0
    } else {
        let blocks = n.div_ceil(BLOCK_F64);
        20 + ceil_log2(blocks) as u64
    }
}

/// Contraction chain length. The bound uses `gamma_K`.
#[doc(hidden)]
#[inline]
pub const fn contraction_depth(k: usize) -> u64 {
    k as u64
}

#[inline]
const fn ceil_log2(blocks: usize) -> u32 {
    if blocks <= 1 {
        0
    } else {
        (blocks - 1).ilog2() + 1
    }
}

/// Largest power of two strictly below `length` (`length >= 2`).
#[inline]
pub(crate) const fn split_point(length: usize) -> usize {
    1usize << (length - 1).ilog2()
}

/// One aligned block range. `hi` is exclusive.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct BlockSpan {
    pub lo: usize,
    pub hi: usize,
}

/// Aligned `2^chunk_exp` block chunks plus one ragged tail. At most four spans.
///
/// `workers <= 1` is the whole range. Returns 0 when `m == 0`.
pub(crate) fn block_spans(blocks: usize, workers: u32, chunk_exp: u32) -> ([BlockSpan; 4], usize) {
    let mut spans = [BlockSpan { lo: 0, hi: 0 }; 4];

    if blocks == 0 {
        return (spans, 0);
    }
    if workers <= 1 {
        spans[0] = BlockSpan { lo: 0, hi: blocks };
        return (spans, 1);
    }

    let chunk = 1usize << chunk_exp.min(63);
    let mut count = 0usize;
    let mut pos = 0usize;

    while pos + chunk <= blocks && count < 4 {
        spans[count] = BlockSpan {
            lo: pos,
            hi: pos + chunk,
        };
        count += 1;
        pos += chunk;
    }

    if pos < blocks && count < 4 {
        spans[count] = BlockSpan {
            lo: pos,
            hi: blocks,
        };
        count += 1;
    }

    (spans, count)
}

/// True when `block_spans` covers every block.
pub(crate) fn spans_cover(blocks: usize, workers: u32, chunk_exp: u32) -> bool {
    let (spans, count) = block_spans(blocks, workers, chunk_exp);
    count > 0 && spans[0].lo == 0 && spans[count - 1].hi == blocks
}

/// Reduce block sums with the streaming counter. Empty input is `+0`.
#[cfg(test)]
pub(crate) fn combine_block_sums(sums: &[f32]) -> f32 {
    reduce_blocks((0, sums.len()), |block| sums[block])
}

/// Combine planned subtree partials with the same `T` additions as the serial tree.
pub(crate) fn combine_planned<T: CanonicalFloat>(blocks: usize, parts: &[(usize, usize, T)]) -> T {
    if blocks == 0 {
        T::ZERO
    } else {
        eval_t(0, blocks, parts)
    }
}

fn eval_t<T: CanonicalFloat>(lo: usize, hi: usize, parts: &[(usize, usize, T)]) -> T {
    if let Some(part) = parts.iter().find(|part| part.0 == lo && part.1 == hi) {
        return part.2;
    }

    let span = hi - lo;
    if span <= 1 {
        return T::ZERO;
    }
    let mid = lo + split_point(span);
    eval_t(lo, mid, parts) + eval_t(mid, hi, parts)
}

pub(crate) fn reduce_blocks<T: CanonicalFloat>(
    blocks: (usize, usize),
    mut block_sum: impl FnMut(usize) -> T,
) -> T {
    let (lo, hi) = blocks;
    if lo >= hi {
        return T::ZERO;
    }

    let mut stack = [T::ZERO; STACK];
    let mut occupied = 0u64;
    for block in lo..hi {
        push(&mut stack, &mut occupied, block_sum(block));
    }

    finish(&stack, occupied)
}

pub(crate) fn push<T: CanonicalFloat>(stack: &mut [T; STACK], occupied: &mut u64, mut sum: T) {
    let mut slot = 0u32;
    while *occupied & (1u64 << slot) != 0 {
        sum = sum + stack[slot as usize];
        *occupied &= !(1u64 << slot);
        slot += 1;
    }

    stack[slot as usize] = sum;
    *occupied |= 1u64 << slot;
}

/// Slot `s` holds the aligned `2^s`-block subtree left of every lower slot, so
/// folding from the lowest slot upward is `T`: `S4 + (S2 + S1)`.
pub(crate) fn finish<T: CanonicalFloat>(stack: &[T; STACK], occupied: u64) -> T {
    if occupied == 0 {
        return T::ZERO;
    }

    let lowest = occupied.trailing_zeros();
    let mut acc = stack[lowest as usize];
    let mut higher = occupied & !(1u64 << lowest);

    while higher != 0 {
        let slot = higher.trailing_zeros();
        acc = acc + stack[slot as usize];
        higher &= higher - 1;
    }

    acc
}

#[inline]
pub(super) fn fold_lanes(lanes: &mut [f32; LANES]) -> f32 {
    let mut width = LANES / 2;
    while width >= 1 {
        for index in 0..width {
            lanes[index] += lanes[index + width];
        }
        width /= 2;
    }

    lanes[0]
}

/// The F64 lane fold: the same binary tree over 32 lanes. A separate body keeps the
/// F32 leaf's generated code exactly as it was.
#[inline]
pub(super) fn fold_lanes_f64(lanes: &mut [f64; LANES_F64]) -> f64 {
    let mut width = LANES_F64 / 2;
    while width >= 1 {
        for index in 0..width {
            lanes[index] += lanes[index + width];
        }
        width /= 2;
    }
    lanes[0]
}

/// Contiguous logical index `i` lives at `ptr.add(i)`.
pub(crate) struct ContiguousLeaf {
    pub ptr: *const f32,
    pub count: usize,
    pub block: usize,
    pub kind: LeafKind,
}

pub(crate) fn contiguous_block(leaf: ContiguousLeaf) -> f32 {
    let ContiguousLeaf {
        ptr,
        count,
        block,
        kind,
    } = leaf;

    match kind {
        LeafKind::Scalar => scalar_block(ptr, count, block),
        LeafKind::Sse => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if super::simd::CpuFeatures::detect().sse2() {
                    #[cfg(test)]
                    note_executed_leaf(LeafKind::Sse);
                    // SAFETY: runtime sse2 check; `ptr` covers `count` initialized f32.
                    return unsafe { sse_block(ptr, count, block) };
                }
            }
            scalar_block(ptr, count, block)
        }
        LeafKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if super::simd::CpuFeatures::detect().avx2() {
                    #[cfg(test)]
                    note_executed_leaf(LeafKind::Avx2);
                    // SAFETY: runtime avx2 check; `ptr` covers `count` initialized f32.
                    return unsafe { avx2_block(ptr, count, block) };
                }
            }
            scalar_block(ptr, count, block)
        }
        LeafKind::Avx512 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if super::simd::CpuFeatures::detect().avx512f() {
                    #[cfg(test)]
                    note_executed_leaf(LeafKind::Avx512);
                    // SAFETY: runtime avx512f check; `ptr` covers `count` initialized f32.
                    return unsafe { avx512_block(ptr, count, block) };
                }
            }
            scalar_block(ptr, count, block)
        }
    }
}

fn scalar_block(ptr: *const f32, n: usize, block: usize) -> f32 {
    #[cfg(test)]
    note_executed_leaf(LeafKind::Scalar);

    let mut lanes = [0.0f32; LANES];
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);

    for index in start..limit {
        // SAFETY: `index < n` and `ptr` is the contiguous f32 base.
        let value = unsafe { ptr.add(index).read() };
        lanes[(index - start) % LANES] += value;
    }

    fold_lanes(&mut lanes)
}

#[cfg(test)]
thread_local! {
    static EXECUTED_LEAVES: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn note_executed_leaf(kind: LeafKind) {
    EXECUTED_LEAVES.with(|leaves| leaves.set(leaves.get() | (1 << kind as u8)));
}

#[cfg(test)]
pub(crate) fn take_executed_leaves() -> u8 {
    EXECUTED_LEAVES.with(|leaves| leaves.replace(0))
}

/// F64 scalar leaf: lane `j` owns `i ≡ j (mod 32)` of a 512-element block.
pub(crate) fn scalar_block_f64(ptr: *const f64, n: usize, block: usize) -> f64 {
    #[cfg(test)]
    note_executed_leaf(LeafKind::Scalar);

    let mut lanes = [0.0f64; LANES_F64];
    let start = block * BLOCK_F64;
    let limit = n.min(start + BLOCK_F64);

    for index in start..limit {
        // SAFETY: `index < n` and `ptr` is the contiguous f64 base.
        let value = unsafe { ptr.add(index).read() };
        lanes[(index - start) % LANES_F64] += value;
    }

    fold_lanes_f64(&mut lanes)
}

/// Strided leaf. `load(i)` is logical element `i`. Lane `j` owns `i ≡ j (mod W)`.
pub(crate) fn strided_block(n: usize, block: usize, mut load: impl FnMut(usize) -> f32) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);

    for index in start..limit {
        lanes[(index - start) % LANES] += load(index);
    }

    fold_lanes(&mut lanes)
}

/// Strided F64 leaf with `W = 32`, `B = 512`.
pub(crate) fn strided_block_f64(n: usize, block: usize, mut load: impl FnMut(usize) -> f64) -> f64 {
    let mut lanes = [0.0f64; LANES_F64];
    let start = block * BLOCK_F64;
    let limit = n.min(start + BLOCK_F64);

    for index in start..limit {
        lanes[(index - start) % LANES_F64] += load(index);
    }

    fold_lanes_f64(&mut lanes)
}

/// Canonical sum of `n` copies of `seed`. Same lane tree as a contiguous buffer of that value.
pub(super) fn repeated_sum(seed: f32, n: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }

    let blocks = n.div_ceil(BLOCK);
    repeated_span(seed, n, BlockSpan { lo: 0, hi: blocks })
}

/// Canonical sum of the copies of `seed` that fall in `span`.
pub(super) fn repeated_span(seed: f32, n: usize, span: BlockSpan) -> f32 {
    reduce_blocks((span.lo, span.hi), |block| {
        strided_block(n, block, |_| seed)
    })
}

/// Canonical sum of `n` contiguous F64 values.
pub(crate) fn reduce_contiguous_f64(ptr: *const f64, n: usize, kind: LeafKind) -> f64 {
    if n == 0 {
        return 0.0;
    }

    let blocks = n.div_ceil(BLOCK_F64);
    reduce_blocks((0, blocks), |block| {
        contiguous_block_f64(ContiguousLeafF64 {
            ptr,
            count: n,
            block,
            kind,
        })
    })
}

pub(crate) fn reduce_contiguous(ptr: *const f32, n: usize, kind: LeafKind) -> f32 {
    if n == 0 {
        return 0.0;
    }

    let blocks = n.div_ceil(BLOCK);
    reduce_blocks((0, blocks), |block| {
        contiguous_block(ContiguousLeaf {
            ptr,
            count: n,
            block,
            kind,
        })
    })
}

/// Byte offset of logical index `index` in row-major order.
#[inline]
pub(crate) fn logical_offset(layout: &Layout, index: usize) -> usize {
    let shape = layout.shape();
    let strides = layout.byte_strides();
    let mut remaining = index;
    let mut offset = layout.byte_offset();

    for axis in (0..shape.len()).rev() {
        let dim = shape[axis].max(1);
        let coord = remaining % dim;
        remaining /= dim;
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[axis]));
    }

    offset
}

pub(crate) use self::sum_to::{
    SumMap, SumToRequest, sum_to_half, sum_to_pooled, sum_to_pooled_f64,
};

pub(crate) use self::leaf_f64::{ContiguousLeafF64, contiguous_block_f64};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use self::leaf::{avx2_block, avx512_block, sse_block};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod leaf;
pub(super) mod leaf_f64;
pub(crate) mod maxsum;
pub(super) mod sum_axes;
pub(super) mod sum_body;
pub(super) mod sum_fast;
pub(super) mod sum_geom;
pub(super) mod sum_launch;
pub(super) mod sum_leaf;
pub(super) mod sum_map;
pub(super) mod sum_to;
pub(super) mod sum_to_f64;
pub(super) mod sum_to_half;
