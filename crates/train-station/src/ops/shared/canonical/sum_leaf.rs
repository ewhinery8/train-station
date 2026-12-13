//! Vector leaves for a mapped leading reduction and a mapped packed suffix.

#![allow(clippy::too_many_arguments)]

use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::canonical::sum_fast::{blocks_of, source_f32};
use crate::ops::shared::canonical::sum_map::SumMapBody;
use crate::ops::shared::canonical::sum_to::SumWork;
use crate::ops::shared::canonical::{BLOCK, BlockSpan, LANES};
use crate::ops::shared::canonical::{STACK, finish, fold_lanes, push, reduce_blocks};
use crate::ops::shared::lanes::{F32x1, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16};

/// Vector accumulators per lane pass: 8 ymm on AVX2 is one 64-destination panel.
const GROUP: usize = 8;
pub(in crate::ops::shared) const PANEL: usize = 64;

pub(in crate::ops::shared) fn write_rows<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    start: usize,
    end: usize,
) {
    let count = end.saturating_sub(start);

    if count == 0 {
        return;
    }

    let mut partial = [0.0f32; LANES * PANEL];
    let blocks = blocks_of(work);
    // One stack array for every panel. Absent on the single-block path.
    let mut scratch = (blocks > 1).then(PanelScratch::new);

    #[cfg(test)]
    if scratch.is_some() {
        crate::ops::shared::tests::panel_allocation::stat(0);
        crate::ops::shared::tests::panel_allocation::stat(2);
    }

    let mut offset = 0;
    while offset < count {
        #[cfg(test)]
        if scratch.is_some() {
            crate::ops::shared::tests::panel_allocation::stat(1);
        }
        let width = PANEL.min(count - offset);
        let origin = start + offset;
        let slice = &mut partial[..LANES * width];

        if let Some(scratch) = scratch.as_mut() {
            publish_blocks(body, work, (origin, slice, blocks), scratch);
        } else {
            fill_rows(body, work, origin, 0, work.per_destination, slice);
            publish(body, work, origin, slice);
        }

        offset += width;
    }
}

struct PanelScratch {
    stacks: [[f32; STACK]; PANEL],
    occupied: [u64; PANEL],
}

impl PanelScratch {
    const fn new() -> Self {
        Self {
            stacks: [[0.0; STACK]; PANEL],
            occupied: [0; PANEL],
        }
    }
}

fn publish<M: SumMapBody>(body: M, work: &SumWork<'_>, start: usize, partial: &[f32]) {
    let count = partial.len() / LANES;
    for (index, &sum) in partial[..count].iter().enumerate() {
        // SAFETY: slot 0 holds the folded panel; the destination covers `[start, start + count)`.
        unsafe { work.destination.add(start + index).write(body.total(sum)) }
    }
}

fn publish_blocks<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    panel: (usize, &mut [f32], usize),
    scratch: &mut PanelScratch,
) {
    let (start, partial, blocks) = panel;
    let count = partial.len() / LANES;
    scratch.occupied[..count].fill(0);

    for block in 0..blocks {
        let step0 = block * BLOCK;
        let limit = work.per_destination.min(step0 + BLOCK);
        fill_rows(body, work, start, step0, limit, partial);
        let stacks = scratch.stacks[..count].iter_mut();
        let used = scratch.occupied[..count].iter_mut();
        for ((stack, occupied), value) in stacks.zip(used).zip(partial.iter()) {
            push(stack, occupied, *value);
        }
    }

    for index in 0..count {
        let total = body.total(finish(&scratch.stacks[index], scratch.occupied[index]));
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        unsafe { work.destination.add(start + index).write(total) }
    }
}

/// The only contribution of `destination` in a same-shape map: not summed.
pub(in crate::ops::shared) fn row_single<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
) -> f32 {
    body.single(body.at_row(scalar_row_seed(work, 0, destination), 0, destination))
}

pub(in crate::ops::shared) fn row_all<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
) -> f32 {
    body.total(row_span(
        body,
        work,
        destination,
        BlockSpan {
            lo: 0,
            hi: blocks_of(work),
        },
    ))
}

pub(in crate::ops::shared) fn row_span<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
    span: BlockSpan,
) -> f32 {
    let broadcast = work.seed_repeat.then(|| scalar_seed(work, destination));

    reduce_blocks((span.lo, span.hi), |block| {
        let start = block * BLOCK;
        let limit = work.per_destination.min(start + BLOCK);
        let mut lanes = [0.0f32; LANES];

        for step in start..limit {
            let seed = match broadcast {
                Some(seed) => seed,
                None => {
                    // SAFETY: the address is an aligned, initialized f32 in this reduction.
                    unsafe {
                        source_f32(work)
                            .add(step * work.destination_count + destination)
                            .read()
                    }
                }
            };
            lanes[(step - start) % LANES] += body.at_row(seed, step, destination);
        }

        fold_lanes(&mut lanes)
    })
}

fn fill_rows<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    dest0: usize,
    step0: usize,
    limit: usize,
    partial: &mut [f32],
) {
    match work.kind {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: `avx512f` is enabled and `partial` covers the destination slice.
        LeafKind::Avx512 => unsafe { fill_avx512(body, work, dest0, step0, limit, partial) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: `avx2` is enabled and `partial` covers the destination slice.
        LeafKind::Avx2 => unsafe { fill_avx2(body, work, dest0, step0, limit, partial) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: `sse2` is enabled and `partial` covers the destination slice.
        LeafKind::Sse => unsafe { fill_sse(body, work, dest0, step0, limit, partial) },
        _ => fill_lanes::<M, F32x1>(body, work, dest0, step0, limit, partial),
    }
}

macro_rules! row_leaf {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the target feature; `partial` is the lane-major slice for `dest0`.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<M: SumMapBody>(
            body: M,
            work: &SumWork<'_>,
            dest0: usize,
            step0: usize,
            limit: usize,
            partial: &mut [f32],
        ) {
            fill_lanes::<M, $lanes>(body, work, dest0, step0, limit, partial);
        }
    };
}

row_leaf!(fill_avx512, "avx512f", F32x16);
row_leaf!(fill_avx2, "avx2", F32x8);
row_leaf!(fill_sse, "sse2", F32x4);

/// Lane `l` receives rows `step0 + l + 64k` in increasing `k`, starting from `+0.0`,
/// then the [`fold_lanes`] tree leaves each destination's block sum in slot 0. Each
/// lane sums in registers and stores its slot once. Only the lanes below the block's
/// row count, rounded up to a power of two, are written and folded: the others would
/// hold `+0.0`, which changes no lane sum (none is `-0.0`).
#[inline(always)]
fn fill_lanes<M: SumMapBody, L: Lanes>(
    body: M,
    work: &SumWork<'_>,
    dest0: usize,
    step0: usize,
    limit: usize,
    partial: &mut [f32],
) {
    let count = partial.len() / LANES;
    let width = L::WIDTH;
    // Lanes past the block's rows hold `+0.0`, and no lane sum is `-0.0` (each starts from
    // `+0.0`), so the fold over the owned power of two is the fold over all 64.
    let owned = limit
        .saturating_sub(step0)
        .clamp(1, LANES)
        .next_power_of_two();

    let shared = (work.seed_repeat && work.dest_stride == 0).then(|| {
        // The splat does not depend on the destination.
        broadcast_seed::<L>(work, dest0)
    });
    let rows = (step0, limit);
    let mut offset = 0;

    while offset + width * GROUP <= count {
        lane_group::<M, L, GROUP>(body, work, shared, (dest0, offset), (rows, owned), partial);
        offset += width * GROUP;
    }

    while offset + width <= count {
        lane_group::<M, L, 1>(body, work, shared, (dest0, offset), (rows, owned), partial);
        offset += width;
    }

    while offset < count {
        let dest = dest0 + offset;
        for lane in 0..owned {
            let mut sum = 0.0f32;
            let mut step = step0 + lane;
            while step < limit {
                sum += body.at_row(scalar_row_seed(work, step, dest), step, dest);
                step += LANES;
            }
            partial[lane * count + offset] = sum;
        }
        offset += 1;
    }

    fold_owned::<L>(partial, owned, count);
}

/// `N` vectors of destinations starting at `dest0 + offset`, every lane.
#[inline(always)]
fn lane_group<M: SumMapBody, L: Lanes, const N: usize>(
    body: M,
    work: &SumWork<'_>,
    shared: Option<L>,
    place: (usize, usize),
    rows: ((usize, usize), usize),
    partial: &mut [f32],
) {
    let (dest0, offset) = place;
    let ((step0, limit), owned) = rows;
    let count = partial.len() / LANES;
    let dest = dest0 + offset;

    for lane in 0..owned {
        let mut sums = [L::splat(0.0); N];
        let mut step = step0 + lane;

        while step < limit {
            // The next lane reads row `step + 1` for this `k`, 16 row visits later.
            if step + 1 < limit {
                body.prefetch_row(step + 1, dest);
            }

            for (index, sum) in sums.iter_mut().enumerate() {
                let column = dest + index * L::WIDTH;
                let seed = match shared {
                    Some(seed) => seed,
                    None => row_seed::<L>(work, step, column),
                };
                *sum = sum.add(body.row(seed, step, column));
            }
            step += LANES;
        }

        for (index, sum) in sums.iter().enumerate() {
            // SAFETY: the lane slice covers these `N` vectors of destinations.
            unsafe {
                sum.store(
                    partial
                        .as_mut_ptr()
                        .add(lane * count + offset + index * L::WIDTH),
                )
            }
        }
    }
}

pub(in crate::ops::shared) fn packed_all<M: SumMapBody>(
    body: M,
    pointer: *const f32,
    count: usize,
    kind: LeafKind,
) -> f32 {
    body.total(packed_span(
        body,
        pointer,
        count,
        BlockSpan {
            lo: 0,
            hi: count.div_ceil(BLOCK),
        },
        kind,
    ))
}

pub(in crate::ops::shared) fn packed_span<M: SumMapBody>(
    body: M,
    pointer: *const f32,
    count: usize,
    span: BlockSpan,
    kind: LeafKind,
) -> f32 {
    reduce_blocks((span.lo, span.hi), |block| match kind {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        LeafKind::Avx512 => unsafe { packed_avx512(body, pointer, count, block) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        LeafKind::Avx2 => unsafe { packed_avx2(body, pointer, count, block) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        LeafKind::Sse => unsafe { packed_sse(body, pointer, count, block) },
        _ => packed_scalar(body, pointer, count, block),
    })
}

/// # Safety
/// `avx512f` is enabled. `pointer` covers `count` initialized f32 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn packed_avx512<M: SumMapBody>(
    body: M,
    pointer: *const f32,
    count: usize,
    block: usize,
) -> f32 {
    packed_lanes::<M, F32x16>(body, pointer, count, block)
}

/// # Safety
/// `avx2` is enabled. `pointer` covers `count` initialized f32 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn packed_avx2<M: SumMapBody>(
    body: M,
    pointer: *const f32,
    count: usize,
    block: usize,
) -> f32 {
    packed_lanes::<M, F32x8>(body, pointer, count, block)
}

/// # Safety
/// `sse2` is enabled. `pointer` covers `count` initialized f32 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn packed_sse<M: SumMapBody>(
    body: M,
    pointer: *const f32,
    count: usize,
    block: usize,
) -> f32 {
    packed_lanes::<M, F32x4>(body, pointer, count, block)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn packed_lanes<M: SumMapBody, L: Lanes>(
    body: M,
    pointer: *const f32,
    count: usize,
    block: usize,
) -> f32 {
    let regs = LANES / L::WIDTH;
    let mut acc = [L::splat(0.0); 16];
    let start = block * BLOCK;
    let limit = count.min(start + BLOCK);
    let mut cursor = start;

    while cursor + LANES <= limit {
        for (reg, slot) in acc.iter_mut().enumerate().take(regs) {
            let index = cursor + reg * L::WIDTH;
            // SAFETY: the address is an aligned, initialized f32 in this reduction.
            let seed = unsafe { L::load(pointer.add(index)) };
            *slot = slot.add(body.pack(seed, index));
        }
        cursor += LANES;
    }

    let mut lanes = [0.0f32; LANES];
    for (reg, slot) in acc.iter().enumerate().take(regs) {
        let mut tmp = [0.0f32; 16];
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        unsafe { slot.store(tmp.as_mut_ptr()) };
        for (lane, value) in tmp.into_iter().enumerate().take(L::WIDTH) {
            lanes[reg * L::WIDTH + lane] = value;
        }
    }

    while cursor < limit {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let value = unsafe { pointer.add(cursor).read() };
        lanes[(cursor - start) % LANES] += body.at_index(value, cursor);
        cursor += 1;
    }

    fold_lanes(&mut lanes)
}

fn packed_scalar<M: SumMapBody>(body: M, pointer: *const f32, count: usize, block: usize) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let start = block * BLOCK;
    let limit = count.min(start + BLOCK);

    for index in start..limit {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let value = unsafe { pointer.add(index).read() };
        lanes[(index - start) % LANES] += body.at_index(value, index);
    }

    fold_lanes(&mut lanes)
}

#[inline(always)]
fn row_seed<L: Lanes>(work: &SumWork<'_>, step: usize, dest: usize) -> L {
    if work.seed_repeat {
        return broadcast_seed::<L>(work, dest);
    }

    let source = source_f32(work);
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe { L::load(source.add(step * work.destination_count + dest)) }
}

#[inline(always)]
fn scalar_row_seed(work: &SumWork<'_>, step: usize, dest: usize) -> f32 {
    if work.seed_repeat {
        return scalar_seed(work, dest);
    }
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe {
        source_f32(work)
            .add(step * work.destination_count + dest)
            .read()
    }
}

#[inline(always)]
fn broadcast_seed<L: Lanes>(work: &SumWork<'_>, dest: usize) -> L {
    let base = source_f32(work);

    if work.dest_stride == 0 {
        // SAFETY: the uniform seed is one aligned, initialized f32.
        let value = unsafe { base.read() };
        return L::splat(value);
    }

    // SAFETY: `dest_stride == 4` and the destination tile stays inside the seed.
    unsafe { L::load(base.add(dest)) }
}

#[inline(always)]
fn scalar_seed(work: &SumWork<'_>, dest: usize) -> f32 {
    let base = source_f32(work);

    if work.dest_stride == 0 {
        // SAFETY: the uniform seed is one aligned, initialized f32.
        return unsafe { base.read() };
    }

    // SAFETY: `dest_stride == 4` and `dest` is inside the seed.
    unsafe { base.add(dest).read() }
}

/// Lane-major fold across destinations, the [`fold_lanes`] pairing. Owned slot `j`
/// is lane `w + W j`, so lane span `s ≥ W` is slot span `s / W`; `W = 1` folds all
/// 64 lanes and leaves the result in slot 0.
#[inline(always)]
fn fold_owned<L: Lanes>(slice: &mut [f32], owned: usize, width: usize) {
    let mut span = owned / 2;
    while span >= 1 {
        for slot in 0..span {
            let (low, high) = slice.split_at_mut((slot + span) * width);
            let low = &mut low[slot * width..(slot + 1) * width];
            let high = &high[..width];
            let mut offset = 0;
            while offset + L::WIDTH <= width {
                // SAFETY: both slices cover this vector.
                unsafe {
                    let pointer = low.as_mut_ptr().add(offset);
                    L::load(pointer)
                        .add(L::load(high.as_ptr().add(offset)))
                        .store(pointer);
                }
                offset += L::WIDTH;
            }

            while offset < width {
                low[offset] += high[offset];
                offset += 1;
            }
        }
        span /= 2;
    }
}
