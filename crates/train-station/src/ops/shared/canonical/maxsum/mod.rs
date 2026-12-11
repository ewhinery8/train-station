//! Canonical max-sum. The softmax family calls this; it does not build a tensor.

#![allow(clippy::too_many_arguments)]

use super::{BLOCK, LANES};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::math::exp::exp_lanes_nonpositive;
use crate::ops::shared::simd::Isa;

/// Global max and the sum of `exp(x - max)` in the canonical block tree.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaxSum {
    pub max: f32,
    pub sum: f32,
}

/// Max-sum of `n` logical elements. `n == 0` is `(-Inf, +0)`.
pub(crate) fn canonical_max_sum(n: usize, load: impl Fn(usize) -> f32) -> MaxSum {
    if n == 0 {
        return MaxSum {
            max: f32::NEG_INFINITY,
            sum: 0.0,
        };
    }

    let blocks = n.div_ceil(BLOCK);
    reduce_range(0, blocks, |block| block_max_sum(n, block, &load))
}

/// Canonical max-sum of a packed row, with the same 64 logical accumulators at every width.
///
/// # Safety
/// `source` covers `count` initialized F32 values, and the host supports `isa`.
pub(crate) unsafe fn packed_max_sum(source: *const f32, count: usize, isa: Option<Isa>) -> MaxSum {
    // SAFETY: the caller proves the initialized span and selected ISA eligibility.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Sse) => packed_sse(source, count),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx2) => packed_avx2(source, count),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx512) => packed_avx512(source, count),
            _ => canonical_max_sum(count, |index| source.add(index).read_unaligned()),
        }
    }
}

macro_rules! packed_max_sum_kernel {
    ($name:ident, $feature:literal, $lanes:ty, $registers:expr) => {
        /// # Safety
        /// The host supports the target features and `source` covers `count` initialized F32s.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(source: *const f32, count: usize) -> MaxSum {
            let mut stack = [MaxSum {
                max: f32::NEG_INFINITY,
                sum: 0.0,
            }; 64];
            let mut occupied = 0u64;

            for block in 0..count.div_ceil(BLOCK) {
                // SAFETY: each block is a bounded subspan and the target features cover its lanes.
                let (sum, _) = unsafe {
                    packed_block::<$lanes, $registers, false>(
                        (source, std::ptr::null_mut()),
                        count,
                        block,
                    )
                };
                push(&mut stack, &mut occupied, sum);
            }

            finish(&stack, occupied)
        }
    };
}

packed_max_sum_kernel!(packed_sse, "sse2", crate::ops::shared::lanes::F32x4, 16);
packed_max_sum_kernel!(packed_avx2, "avx2,fma", crate::ops::shared::lanes::F32x8, 8);
packed_max_sum_kernel!(
    packed_avx512,
    "avx512f",
    crate::ops::shared::lanes::F32x16,
    4
);

/// [`packed_max_sum`] of a row of at most one block that also keeps each `exp(x - max)`
/// term in the matching slot of the destination, so a softmax divides them in place and
/// forms no exponential twice. The flag says whether the terms were kept: a row longer
/// than a block, a scalar lane, or a block that takes the ordered walk keeps none.
///
/// # Safety
/// `pointers` cover `count` initialized F32 values and `count` exclusive F32 slots that
/// do not overlap them, and the host supports `isa`.
pub(crate) unsafe fn stored_max_sum(
    pointers: (*const f32, *mut f32),
    count: usize,
    isa: Option<Isa>,
) -> (MaxSum, bool) {
    // SAFETY: the caller proves both spans and the selected ISA.
    unsafe {
        if count == 0 || count > BLOCK {
            return (packed_max_sum(pointers.0, count, isa), false);
        }

        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Sse) => stored_sse(pointers, count),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx2) => stored_avx2(pointers, count),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx512) => stored_avx512(pointers, count),
            _ => (packed_max_sum(pointers.0, count, isa), false),
        }
    }
}

macro_rules! stored_max_sum_kernel {
    ($name:ident, $feature:literal, $lanes:ty, $registers:expr) => {
        /// # Safety
        /// The host supports the target features; `pointers` cover `count` initialized
        /// F32s and `count` exclusive slots apart from them, and `count` is one block.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(pointers: (*const f32, *mut f32), count: usize) -> (MaxSum, bool) {
            // SAFETY: one block is the whole row, and the features cover its lanes.
            unsafe { packed_block::<$lanes, $registers, true>(pointers, count, 0) }
        }
    };
}

stored_max_sum_kernel!(stored_sse, "sse2", crate::ops::shared::lanes::F32x4, 16);
stored_max_sum_kernel!(stored_avx2, "avx2,fma", crate::ops::shared::lanes::F32x8, 8);
stored_max_sum_kernel!(
    stored_avx512,
    "avx512f",
    crate::ops::shared::lanes::F32x16,
    4
);

/// The maximum over the block's full vectors, and the position after them.
///
/// Four comparison chains, so the pass is not bound by the latency of one. Their order is
/// not the ordered walk's, which can only pick another bit pattern among zeros and NaNs: a
/// NaN in any lane gives NaN here, and the caller sends a block whose maximum is a NaN, a
/// zero or an infinity to the ordered walk.
///
/// # Safety
/// `source` covers `[start, limit)` initialized F32s and the host supports `L`.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn vector_maximum<L: Lanes>(
    source: *const f32,
    (start, limit): (usize, usize),
) -> (f32, usize) {
    const CHAINS: usize = 4;

    // SAFETY: every load is one full vector below `limit`.
    unsafe {
        let mut maxima = [L::splat(f32::NEG_INFINITY); CHAINS];
        let zero = L::splat(0.0);
        let mut unordered = zero.cmpne(zero);
        let mut index = start;

        while index + CHAINS * L::WIDTH <= limit {
            for (chain, maximum) in maxima.iter_mut().enumerate() {
                let values = L::load(source.add(index + chain * L::WIDTH));
                unordered = unordered.or(values.cmpne(values));
                *maximum = L::select(maximum.cmpge(values), *maximum, values);
            }
            index += CHAINS * L::WIDTH;
        }

        while index + L::WIDTH <= limit {
            let values = L::load(source.add(index));
            unordered = unordered.or(values.cmpne(values));
            maxima[0] = L::select(maxima[0].cmpge(values), maxima[0], values);
            index += L::WIDTH;
        }

        if unordered.any() {
            return (f32::NAN, index);
        }

        let low = L::select(maxima[0].cmpge(maxima[1]), maxima[0], maxima[1]);
        let high = L::select(maxima[2].cmpge(maxima[3]), maxima[2], maxima[3]);
        let mut lanes = [f32::NEG_INFINITY; 16];
        L::select(low.cmpge(high), low, high).store(lanes.as_mut_ptr());
        let maximum = lanes[..L::WIDTH]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, first_max);

        (maximum, index)
    }
}

/// One vector of `exp(x - max)` terms at `position`, kept in the destination with `STORE`.
/// A function and not a closure: a closure made in a lane-generic body has none of the
/// caller's target features.
///
/// # Safety
/// As for [`packed_block`], with one full vector at `position` in both spans.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn terms<L: Lanes, const STORE: bool>(
    (source, destination): (*const f32, *mut f32),
    position: usize,
    max: f32,
) -> L {
    // SAFETY: the caller proves one full vector at `position` in both spans.
    unsafe {
        // `max` is finite and no lane is NaN, so every difference is at or below zero.
        let terms = exp_lanes_nonpositive(L::load(source.add(position)).sub(L::splat(max)));
        if STORE {
            terms.store(destination.add(position));
        }

        terms
    }
}

/// With `STORE`, every `exp(x - max)` term the block sums is also written to its slot
/// of the destination, and the flag is true; the ordered walk writes none.
///
/// # Safety
/// `source` covers `count` initialized F32s, `block` is in range, the host supports `L`,
/// and `REGISTERS * L::WIDTH == LANES`. With `STORE`, the destination covers `count`
/// exclusive F32 slots apart from the source.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn packed_block<L: Lanes, const REGISTERS: usize, const STORE: bool>(
    (source, destination): (*const f32, *mut f32),
    count: usize,
    block: usize,
) -> (MaxSum, bool) {
    let start = block * BLOCK;
    let limit = count.min(start + BLOCK);

    // SAFETY: this block and every scalar/vector load below stay in the initialized span.
    unsafe {
        let load = |index| source.add(index).read_unaligned();
        let (mut max, mut index) = vector_maximum::<L>(source, (start, limit));
        let mut lanes = [0.0; LANES];

        for position in index..limit {
            max = first_max(max, load(position));
        }

        // Regrouping equal zeros or NaNs can change the winning bit pattern.
        // Keep the original ordered walk for those blocks and nonfinite arithmetic.
        if !max.is_finite() || max == 0.0 {
            return (block_max_sum(count, block, &load), false);
        }

        let pointers = (source, destination);
        let mut sums = [L::splat(0.0); REGISTERS];
        index = start;
        while index + LANES <= limit {
            for (register, sum) in sums.iter_mut().enumerate() {
                let position = index + register * L::WIDTH;
                *sum = sum.add(terms::<L, STORE>(pointers, position, max));
            }
            index += LANES;
        }

        // A partial group updates only its existing canonical lanes. No padded addition
        // may enter a lane's chain, even when the padding would be zero.
        for (register, sum) in sums.iter_mut().enumerate() {
            let position = index + register * L::WIDTH;
            if position + L::WIDTH <= limit {
                *sum = sum.add(terms::<L, STORE>(pointers, position, max));
            }
            sum.store(lanes.as_mut_ptr().add(register * L::WIDTH));
        }

        let tail = index + (limit - index) / L::WIDTH * L::WIDTH;
        for position in tail..limit {
            let term = exp_f32(load(position) - max);
            if STORE {
                destination.add(position).write_unaligned(term);
            }
            lanes[(position - start) % LANES] += term;
        }

        let sum = fold_packed_lanes::<L>(&mut lanes);
        (MaxSum { max, sum }, STORE)
    }
}

/// # Safety
/// The host supports `L`, whose width divides `LANES`.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn fold_packed_lanes<L: Lanes>(lanes: &mut [f32; LANES]) -> f32 {
    let mut width = LANES / 2;
    while width > 0 {
        let mut index = 0;
        // SAFETY: both halves cover width initialized lanes; stores touch only the
        // lower half, and each complete vector remains inside its respective half.
        unsafe {
            while index + L::WIDTH <= width {
                let left = L::load(lanes.as_ptr().add(index));
                let right = L::load(lanes.as_ptr().add(index + width));
                left.add(right).store(lanes.as_mut_ptr().add(index));
                index += L::WIDTH;
            }
        }

        for position in index..width {
            lanes[position] += lanes[position + width];
        }
        width /= 2;
    }

    lanes[0]
}

/// One canonical combine. Addition order is the left term, then the right term.
///
/// A `-Inf` maximum means every element is `-Inf`, so its sum is exactly 0 and
/// contributes nothing; `exp(-Inf - -Inf)` would be NaN.
pub(crate) fn combine_max_sum(left: MaxSum, right: MaxSum) -> MaxSum {
    let max = first_max(left.max, right.max);

    if max == f32::NEG_INFINITY {
        return MaxSum { max, sum: 0.0 };
    }

    let sum = left.sum * exp_f32(left.max - max) + right.sum * exp_f32(right.max - max);

    MaxSum { max, sum }
}

pub(crate) fn block_max_sum(n: usize, block: usize, load: &impl Fn(usize) -> f32) -> MaxSum {
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);
    let mut max = load(start);
    for index in start + 1..limit {
        max = first_max(max, load(index));
    }

    if max == f32::NEG_INFINITY {
        return MaxSum { max, sum: 0.0 };
    }

    let mut lanes = [0.0f32; LANES];
    for index in start..limit {
        lanes[(index - start) % LANES] += exp_f32(load(index) - max);
    }

    MaxSum {
        max,
        sum: fold_lanes(&mut lanes),
    }
}

pub(crate) fn reduce_range(
    lo: usize,
    hi: usize,
    mut block_sum: impl FnMut(usize) -> MaxSum,
) -> MaxSum {
    let mut stack = [MaxSum {
        max: f32::NEG_INFINITY,
        sum: 0.0,
    }; 64];
    let mut occupied = 0u64;

    for block in lo..hi {
        push(&mut stack, &mut occupied, block_sum(block));
    }

    finish(&stack, occupied)
}

fn push(stack: &mut [MaxSum; 64], occupied: &mut u64, mut sum: MaxSum) {
    let mut slot = 0u32;
    while *occupied & (1u64 << slot) != 0 {
        sum = combine_max_sum(sum, stack[slot as usize]);
        *occupied &= !(1u64 << slot);
        slot += 1;
    }

    stack[slot as usize] = sum;
    *occupied |= 1u64 << slot;
}

fn finish(stack: &[MaxSum; 64], occupied: u64) -> MaxSum {
    if occupied == 0 {
        return MaxSum {
            max: f32::NEG_INFINITY,
            sum: 0.0,
        };
    }

    let lowest = occupied.trailing_zeros();
    let mut acc = stack[lowest as usize];
    let mut higher = occupied & !(1u64 << lowest);
    while higher != 0 {
        let slot = higher.trailing_zeros();
        acc = combine_max_sum(acc, stack[slot as usize]);
        higher &= higher - 1;
    }

    acc
}

fn fold_lanes(lanes: &mut [f32; LANES]) -> f32 {
    let mut width = LANES / 2;
    while width >= 1 {
        for index in 0..width {
            lanes[index] += lanes[index + width];
        }
        width /= 2;
    }

    lanes[0]
}

/// First NaN wins. A tie keeps the earlier value, including its zero sign.
fn first_max(left: f32, right: f32) -> f32 {
    if left.is_nan() || (left >= right && !right.is_nan()) {
        left
    } else {
        right
    }
}

fn exp_f32(value: f32) -> f32 {
    let mut out = 0.0f32;
    // SAFETY: `out` is one exclusive f32 slot.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut out) };
    out
}

#[cfg(test)]
mod tests;
