//! One fixed max-sum tree for F64 and widened half rows at every register width.

use crate::ops::logsumexp::kernels::typed::{Exp, FirstMax, Float, Source, Storage, exponential};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::simd::Isa;

#[derive(Clone, Copy, Debug)]
pub(super) struct Stats<A> {
    pub(super) max: A,
    pub(super) sum: A,
}

#[inline]
fn first_max<A: Float>(left: A, right: A) -> A {
    if left.is_nan() || (left >= right && !right.is_nan()) {
        left
    } else {
        right
    }
}

fn combine<A: Float>(left: Stats<A>, right: Stats<A>) -> Stats<A> {
    let max = first_max(left.max, right.max);
    if max == A::NEG_INFINITY {
        return Stats { max, sum: A::ZERO };
    }

    let sum = left.sum * exponential(left.max - max) + right.sum * exponential(right.max - max);
    Stats { max, sum }
}

pub(super) fn max_sum<S: Storage>(
    source: &Source<'_, S>,
    row: usize,
    isa: Option<Isa>,
) -> Stats<S::Acc> {
    let extent = source.extent();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match isa {
        // SAFETY: the kernel's host gate proved the selected target features.
        Some(Isa::Sse) => return unsafe { sse(source, row, extent) },
        // SAFETY: the kernel's host gate proved the selected target features.
        Some(Isa::Avx2) => return unsafe { avx2(source, row, extent) },
        // SAFETY: the kernel's host gate proved the selected target features.
        Some(Isa::Avx512) => return unsafe { avx512(source, row, extent) },
        None => {}
    }
    let _ = isa;
    // SAFETY: the scalar register needs no optional host features.
    unsafe { reduce::<S, <S::Acc as LaneElement>::Scalar, 64>(source, row, extent) }
}

macro_rules! isa {
    ($name:ident, $feature:literal, $register:ident, $registers:expr) => {
        /// # Safety
        /// The host supports the target features; `extent` covers one initialized input row.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<S: Storage>(
            source: &Source<'_, S>,
            row: usize,
            extent: usize,
        ) -> Stats<S::Acc> {
            // SAFETY: the caller proves host eligibility and the input row's initialized span.
            unsafe {
                reduce::<S, <S::Acc as LaneElement>::$register, $registers>(source, row, extent)
            }
        }
    };
}
isa!(sse, "sse2", Sse, 16);
isa!(avx2, "avx2,fma", Avx2, 8);
isa!(avx512, "avx512f", Avx512, 4);

/// # Safety
/// The row covers `extent` initialized values and the host supports `L`. `REGISTERS` covers
/// the canonical lane count divided by `L::WIDTH` (unused slots stay outside the tree).
#[inline(always)]
unsafe fn reduce<S: Storage, L: LaneOps<Elem = S::Acc>, const REGISTERS: usize>(
    source: &Source<'_, S>,
    row: usize,
    extent: usize,
) -> Stats<S::Acc> {
    let empty = Stats {
        max: S::Acc::NEG_INFINITY,
        sum: S::Acc::ZERO,
    };

    let mut stack = [empty; 64];
    let mut occupied = 0u64;

    for block in 0..extent.div_ceil(S::Acc::BLOCK) {
        // SAFETY: each block is bounded by this initialized row and uses the selected ISA.
        let mut stats = unsafe { block_sum::<S, L, REGISTERS>(source, row, (block, extent)) };
        let mut slot = 0;
        while occupied & (1u64 << slot) != 0 {
            stats = combine(stats, stack[slot]);
            occupied &= !(1u64 << slot);
            slot += 1;
        }

        stack[slot] = stats;
        occupied |= 1u64 << slot;
    }

    if occupied == 0 {
        return empty;
    }

    let lowest = occupied.trailing_zeros();
    let mut stats = stack[lowest as usize];
    occupied &= !(1u64 << lowest);

    while occupied != 0 {
        let slot = occupied.trailing_zeros();
        stats = combine(stats, stack[slot as usize]);
        occupied &= occupied - 1;
    }

    stats
}

/// # Safety
/// The host supports `L`, and every complete vector is bounded by the initialized row extent.
#[inline(always)]
unsafe fn block_sum<S: Storage, L: LaneOps<Elem = S::Acc>, const REGISTERS: usize>(
    source: &Source<'_, S>,
    row: usize,
    (block, extent): (usize, usize),
) -> Stats<S::Acc> {
    let start = block * S::Acc::BLOCK;
    let limit = extent.min(start + S::Acc::BLOCK);
    let mut maxima = L::splat(S::Acc::NEG_INFINITY);
    let mut cursor = start;

    while cursor + L::WIDTH <= limit {
        // SAFETY: this complete vector remains within the initialized row.
        let values = unsafe { source.load::<L>(row, cursor) };
        maxima = L::run_binary(FirstMax, maxima, values);
        cursor += L::WIDTH;
    }

    let mut lanes = [S::Acc::ZERO; 64];
    // SAFETY: the local array covers every supported register width.
    unsafe { maxima.store(lanes.as_mut_ptr()) };

    let mut max = lanes[..L::WIDTH]
        .iter()
        .copied()
        .fold(S::Acc::NEG_INFINITY, first_max);

    for step in cursor..limit {
        max = first_max(max, source.read(row, step));
    }
    // Preserve the logical winner's sign/payload when regrouping could change it.
    if !max.is_finite() || max == S::Acc::ZERO {
        max = source.read(row, start);
        for step in start + 1..limit {
            max = first_max(max, source.read(row, step));
        }
    }

    if max == S::Acc::NEG_INFINITY {
        return Stats {
            max,
            sum: S::Acc::ZERO,
        };
    }

    let mut sums = [L::splat(S::Acc::ZERO); REGISTERS];
    let registers = S::Acc::LANES / L::WIDTH;
    cursor = start;

    while cursor + S::Acc::LANES <= limit {
        for (index, sum) in sums.iter_mut().enumerate().take(registers) {
            // SAFETY: the complete canonical group fits within this input block.
            let values = unsafe { source.load::<L>(row, cursor + index * L::WIDTH) };
            *sum = sum.add(L::run_unary(Exp, values.sub(L::splat(max))));
        }
        cursor += S::Acc::LANES;
    }

    for (index, sum) in sums.iter_mut().enumerate().take(registers) {
        let step = cursor + index * L::WIDTH;
        if step + L::WIDTH <= limit {
            // SAFETY: only a complete remaining vector enters the fixed lane chains.
            let values = unsafe { source.load::<L>(row, step) };
            *sum = sum.add(L::run_unary(Exp, values.sub(L::splat(max))));
        }

        // SAFETY: the canonical register groups partition the initialized local lanes.
        unsafe { sum.store(lanes.as_mut_ptr().add(index * L::WIDTH)) };
    }

    let tail = cursor + (limit - cursor) / L::WIDTH * L::WIDTH;
    for step in tail..limit {
        let lane = (step - start) % S::Acc::LANES;
        lanes[lane] = lanes[lane] + exponential(source.read(row, step) - max);
    }

    // Fold the lane totals by halves so the summation order is the same for every register width.
    let mut width = S::Acc::LANES / 2;
    while width > 0 {
        for index in 0..width {
            lanes[index] = lanes[index] + lanes[index + width];
        }
        width /= 2;
    }

    Stats { max, sum: lanes[0] }
}
