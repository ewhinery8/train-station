//! Canonical forward and backward row sums. Every ISA adds the same lane and block tree.
//!
//! F32 uses 64 lanes and 1024-element blocks. F64 uses 32 lanes and 512-element blocks.
//! SSE, AVX2 and AVX-512 hold that lane row in 16, 8 and 4 registers. A partial block
//! finishes in scalar lanes. No FMA: each contribution is one add.

use std::ops::Add;

use crate::ops::shared::canonical::{CanonicalFloat, LANES, LANES_F64, LeafKind, reduce_blocks};
use crate::ops::shared::lane_ops::LaneElement;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::simd::CpuFeatures;
use crate::ops::shared::simd::Isa;

#[inline]
pub(crate) fn mapped_isa<F: VectorFloat>(
    isa: Option<Isa>,
    count: usize,
    load: impl FnMut(usize) -> F,
) -> F {
    if isa.is_none() {
        return crate::ops::layer_norm::storage::sum(count, F::SUM_LANES, load);
    }

    mapped_at(kind(isa), count, load)
}

#[inline]
pub(crate) fn pair_isa<F: VectorFloat>(
    isa: Option<Isa>,
    count: usize,
    load: impl FnMut(usize) -> (F, F),
) -> (F, F) {
    let total = pair_at(kind(isa), count, load);
    (total.0, total.1)
}

#[inline]
fn kind(isa: Option<Isa>) -> LeafKind {
    match isa {
        None => LeafKind::Scalar,
        Some(Isa::Sse) => LeafKind::Sse,
        Some(Isa::Avx2) => LeafKind::Avx2,
        Some(Isa::Avx512) => LeafKind::Avx512,
    }
}

/// Float a row sum can accumulate in canonical lanes.
pub(crate) trait VectorFloat: CanonicalFloat + LaneElement {
    /// Canonical lanes in one leaf: 64 for F32, 32 for F64.
    const SUM_LANES: usize;
}

impl VectorFloat for f32 {
    const SUM_LANES: usize = LANES;
}

impl VectorFloat for f64 {
    const SUM_LANES: usize = LANES_F64;
}

/// Sum of `load` over `count` logical elements, in the canonical block tree.
///
/// `features` is the owning runtime's hardware-intersected effective feature set.
/// Addition does not use FMA.
#[inline]
pub(crate) fn reduce_mapped<F: VectorFloat>(
    features: CpuFeatures,
    count: usize,
    load: impl FnMut(usize) -> F,
) -> F {
    mapped_at(leaf_for(features), count, load)
}

/// One traversal, two component sums. Each component uses the canonical tree.
#[inline]
pub(crate) fn reduce_pair<F: VectorFloat>(
    features: CpuFeatures,
    count: usize,
    load: impl FnMut(usize) -> (F, F),
) -> (F, F) {
    let total = pair_at(leaf_for(features), count, load);
    (total.0, total.1)
}

/// Widest sum leaf inside the runtime's effective features. Sum does not require FMA.
fn leaf_for(features: CpuFeatures) -> LeafKind {
    LeafKind::from_features(features)
}

fn mapped_at<F: VectorFloat>(kind: LeafKind, count: usize, mut load: impl FnMut(usize) -> F) -> F {
    let kind = resolve(kind);
    let blocks = count.div_ceil(F::SUM_LANES * 16);
    reduce_blocks((0, blocks), |index| {
        block_mapped(SumBlock { kind, count, index }, &mut load)
    })
}

fn pair_at<F: VectorFloat>(
    kind: LeafKind,
    count: usize,
    mut load: impl FnMut(usize) -> (F, F),
) -> Pair<F> {
    let kind = resolve(kind);
    let blocks = count.div_ceil(F::SUM_LANES * 16);
    reduce_blocks((0, blocks), |index| {
        block_pair(SumBlock { kind, count, index }, &mut load)
    })
}

fn resolve(kind: LeafKind) -> LeafKind {
    let features = CpuFeatures::detect();
    match kind {
        LeafKind::Sse if features.sse2() => LeafKind::Sse,
        LeafKind::Avx2 if features.avx2() => LeafKind::Avx2,
        LeafKind::Avx512 if features.avx512f() => LeafKind::Avx512,
        _ => LeafKind::Scalar,
    }
}

#[derive(Clone, Copy)]
struct SumBlock {
    kind: LeafKind,
    count: usize,
    index: usize,
}

fn block_mapped<F: VectorFloat>(block: SumBlock, load: &mut impl FnMut(usize) -> F) -> F {
    let SumBlock { kind, count, index } = block;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match kind {
        // SAFETY: `resolve` returns SSE only when the host has SSE2.
        LeafKind::Sse => return unsafe { mapped_sse(count, index, load) },
        // SAFETY: `resolve` returns AVX2 only when the host has AVX2.
        LeafKind::Avx2 => return unsafe { mapped_avx2(count, index, load) },
        // SAFETY: `resolve` returns AVX-512 only when the host has AVX-512F.
        LeafKind::Avx512 => return unsafe { mapped_avx512(count, index, load) },
        LeafKind::Scalar => {}
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = kind;

    scalar_mapped(count, index, load)
}

fn block_pair<F: VectorFloat>(block: SumBlock, load: &mut impl FnMut(usize) -> (F, F)) -> Pair<F> {
    let SumBlock { kind, count, index } = block;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match kind {
        // SAFETY: `resolve` returns SSE only when the host has SSE2.
        LeafKind::Sse => return unsafe { pair_sse(count, index, load) },
        // SAFETY: `resolve` returns AVX2 only when the host has AVX2.
        LeafKind::Avx2 => return unsafe { pair_avx2(count, index, load) },
        // SAFETY: `resolve` returns AVX-512 only when the host has AVX-512F.
        LeafKind::Avx512 => return unsafe { pair_avx512(count, index, load) },
        LeafKind::Scalar => {}
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = kind;

    scalar_pair(count, index, load)
}

fn scalar_mapped<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> F,
) -> F {
    let mut lanes = [F::ZERO; LANES];
    let start = block * F::SUM_LANES * 16;
    let limit = count.min(start + F::SUM_LANES * 16);

    for index in start..limit {
        let slot = &mut lanes[(index - start) % F::SUM_LANES];
        *slot = *slot + load(index);
    }

    fold(&mut lanes[..F::SUM_LANES])
}

fn scalar_pair<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> (F, F),
) -> Pair<F> {
    let mut first = [F::ZERO; LANES];
    let mut second = [F::ZERO; LANES];
    let start = block * F::SUM_LANES * 16;
    let limit = count.min(start + F::SUM_LANES * 16);

    for index in start..limit {
        let slot = (index - start) % F::SUM_LANES;
        let (left, right) = load(index);
        first[slot] = first[slot] + left;
        second[slot] = second[slot] + right;
    }

    Pair(
        fold(&mut first[..F::SUM_LANES]),
        fold(&mut second[..F::SUM_LANES]),
    )
}

/// # Safety
/// The host supports SSE2. `load` reads initialized values for this block.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn mapped_sse<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> F,
) -> F {
    accumulate::<F, F::Sse, 16>(count, block, load)
}

/// # Safety
/// The host supports AVX2. `load` reads initialized values for this block.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn mapped_avx2<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> F,
) -> F {
    accumulate::<F, F::Avx2, 8>(count, block, load)
}

/// # Safety
/// The host supports AVX-512F. `load` reads initialized values for this block.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn mapped_avx512<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> F,
) -> F {
    accumulate::<F, F::Avx512, 4>(count, block, load)
}

/// # Safety
/// The host supports SSE2. `load` reads initialized values for this block.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn pair_sse<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> (F, F),
) -> Pair<F> {
    accumulate_pair::<F, F::Sse, 16>(count, block, load)
}

/// # Safety
/// The host supports AVX2. `load` reads initialized values for this block.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pair_avx2<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> (F, F),
) -> Pair<F> {
    accumulate_pair::<F, F::Avx2, 8>(count, block, load)
}

/// # Safety
/// The host supports AVX-512F. `load` reads initialized values for this block.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn pair_avx512<F: VectorFloat>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> (F, F),
) -> Pair<F> {
    accumulate_pair::<F, F::Avx512, 4>(count, block, load)
}

/// Full lane-rows stay in registers; the tail uses the same slots.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn accumulate<F, L, const REGISTERS: usize>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> F,
) -> F
where
    F: VectorFloat,
    L: LaneOps<Elem = F>,
{
    debug_assert_eq!(REGISTERS * L::WIDTH, F::SUM_LANES);

    let mut partial = [L::splat(F::ZERO); REGISTERS];
    let start = block * F::SUM_LANES * 16;
    let limit = count.min(start + F::SUM_LANES * 16);
    let mut cursor = start;

    while cursor + F::SUM_LANES <= limit {
        for (register, sum) in partial.iter_mut().enumerate() {
            let mut values = [F::ZERO; 16];
            let origin = cursor + register * L::WIDTH;

            for (lane, slot) in values.iter_mut().take(L::WIDTH).enumerate() {
                *slot = load(origin + lane);
            }

            // SAFETY: the local array covers this register, and the feature guard covers `L`.
            *sum = sum.add(unsafe { L::load(values.as_ptr()) });
        }

        cursor += F::SUM_LANES;
    }

    let mut lanes = [F::ZERO; LANES];
    store_partial(&partial, &mut lanes[..F::SUM_LANES]);

    while cursor < limit {
        let slot = (cursor - start) % F::SUM_LANES;
        lanes[slot] = lanes[slot] + load(cursor);
        cursor += 1;
    }

    fold(&mut lanes[..F::SUM_LANES])
}

/// Both components of one block, with the same lane assignment as [`accumulate`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn accumulate_pair<F, L, const REGISTERS: usize>(
    count: usize,
    block: usize,
    load: &mut impl FnMut(usize) -> (F, F),
) -> Pair<F>
where
    F: VectorFloat,
    L: LaneOps<Elem = F>,
{
    debug_assert_eq!(REGISTERS * L::WIDTH, F::SUM_LANES);

    let mut first = [L::splat(F::ZERO); REGISTERS];
    let mut second = [L::splat(F::ZERO); REGISTERS];
    let start = block * F::SUM_LANES * 16;
    let limit = count.min(start + F::SUM_LANES * 16);
    let mut cursor = start;

    while cursor + F::SUM_LANES <= limit {
        for register in 0..REGISTERS {
            let mut left = [F::ZERO; 16];
            let mut right = [F::ZERO; 16];
            let origin = cursor + register * L::WIDTH;

            for (lane, (left_slot, right_slot)) in left
                .iter_mut()
                .zip(right.iter_mut())
                .take(L::WIDTH)
                .enumerate()
            {
                let (value, product) = load(origin + lane);
                *left_slot = value;
                *right_slot = product;
            }

            // SAFETY: both local arrays cover this register, and the feature guard covers `L`.
            first[register] = first[register].add(unsafe { L::load(left.as_ptr()) });
            // SAFETY: `right` has the same initialized prefix and feature guard as `left`.
            second[register] = second[register].add(unsafe { L::load(right.as_ptr()) });
        }

        cursor += F::SUM_LANES;
    }

    let mut left_lanes = [F::ZERO; LANES];
    let mut right_lanes = [F::ZERO; LANES];
    store_partial(&first, &mut left_lanes[..F::SUM_LANES]);
    store_partial(&second, &mut right_lanes[..F::SUM_LANES]);

    while cursor < limit {
        let slot = (cursor - start) % F::SUM_LANES;
        let (value, product) = load(cursor);
        left_lanes[slot] = left_lanes[slot] + value;
        right_lanes[slot] = right_lanes[slot] + product;
        cursor += 1;
    }

    Pair(
        fold(&mut left_lanes[..F::SUM_LANES]),
        fold(&mut right_lanes[..F::SUM_LANES]),
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn store_partial<F, L>(partial: &[L], lanes: &mut [F])
where
    F: VectorFloat,
    L: LaneOps<Elem = F>,
{
    for (register, sum) in partial.iter().enumerate() {
        // SAFETY: register widths partition the canonical lane row, which fits in `lanes`.
        unsafe { sum.store(lanes.as_mut_ptr().add(register * L::WIDTH)) };
    }
}

fn fold<T: CanonicalFloat>(lanes: &mut [T]) -> T {
    let mut width = lanes.len() / 2;

    while width > 0 {
        for index in 0..width {
            lanes[index] = lanes[index] + lanes[index + width];
        }
        width /= 2;
    }

    lanes[0]
}

/// Two component sums that share one canonical tree walk.
#[derive(Clone, Copy)]
pub(crate) struct Pair<F>(pub(crate) F, pub(crate) F);

impl<F: CanonicalFloat> Add for Pair<F> {
    type Output = Self;

    #[inline(always)]
    fn add(self, right: Self) -> Self {
        Self(self.0 + right.0, self.1 + right.1)
    }
}

impl<F: CanonicalFloat> CanonicalFloat for Pair<F> {
    const ZERO: Self = Self(F::ZERO, F::ZERO);
}

#[cfg(test)]
mod tests;
