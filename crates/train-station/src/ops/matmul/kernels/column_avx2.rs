//! AVX2+FMA leaves of the one-column contraction tree, for rows read one at a time.
//!
//! One output is the canonical sum tree over its `left[k] * right[k]` terms with fused
//! leaves: lane `j` of a block takes the terms congruent to `j` in ascending order as
//! `fma(left, right, lane)`. Eight vector accumulators are the tree's lane row, so a block
//! is bound by the FMA ports rather than by FMA latency.

use std::mem::MaybeUninit;

use super::lanes_avx2::{Avx2Lanes, fold_accumulators, started};
use crate::ops::matmul::column::{
    Ahead, BLOCK_BYTES, ColumnRows, LANE_ROW_BYTES, block_terms, lane_row,
};
use crate::ops::shared::arch;
use crate::ops::shared::canonical::{CanonicalFloat, STACK, finish, push};

/// Vector accumulators in a leaf. With `LANES` lanes each they are the tree's lane row.
pub(in crate::ops::matmul) const ACCUMULATORS: usize = 8;

const _: () = assert!(ACCUMULATORS * <f32 as Avx2Lanes>::LANES == lane_row::<f32>());
const _: () = assert!(ACCUMULATORS * <f64 as Avx2Lanes>::LANES == lane_row::<f64>());

/// Bytes in a cache line.
const LINE_BYTES: usize = 64;

/// How far before its loads a far leaf asks for an operand: one page.
const AHEAD_BYTES: usize = 4096;

/// Rows whose counters advance together when a block of an operand is gathered for them.
const GROUP: usize = 16;

/// Elements a gathered block may hold: the F32 block, which is the larger.
const GATHERED: usize = BLOCK_BYTES / size_of::<f32>();

/// One leaf block: `count` adjacent terms, at most a block, of one output.
///
/// Lane `j` of the tree is lane `j % LANES` of accumulator `j / LANES`. Lane zero starts
/// from `+0.0`; a lane past the block's last term stays `-0.0`, the identity. `AHEAD` is
/// the [`Ahead`] choice.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller. Both operands hold `count` adjacent elements.
#[inline(always)]
unsafe fn block<T: Avx2Lanes, const AHEAD: u8>(left: *const T, right: *const T, count: usize) -> T {
    let lanes = T::LANES;
    let round = ACCUMULATORS * lanes;

    // SAFETY: every load is below `count`; masked loads read only the selected lanes, and
    // a prefetch reads no memory and ignores unmapped addresses.
    unsafe {
        let mut sums = started::<T>();
        let mut term = 0usize;

        while term + round <= count {
            if AHEAD >= Ahead::Left as u8 {
                ahead(left.add(term));
            }
            if AHEAD >= Ahead::Both as u8 {
                ahead(right.add(term));
            }

            for (index, sum) in sums.iter_mut().enumerate() {
                let at = term + index * lanes;
                *sum = T::fused(T::load(left.add(at)), T::load(right.add(at)), *sum);
            }
            term += round;
        }

        if term < count {
            sums = tail(left.add(term), right.add(term), (count - term, sums));
        }

        fold_accumulators(sums)
    }
}

/// Asks the cache for the lane row that starts [`AHEAD_BYTES`] past `terms`.
///
/// # Safety
/// AVX is enabled in the caller.
#[inline(always)]
unsafe fn ahead<T>(terms: *const T) {
    let first = terms.cast::<i8>().wrapping_add(AHEAD_BYTES);

    for line in 0..LANE_ROW_BYTES / LINE_BYTES {
        // SAFETY: a prefetch reads no memory and ignores unmapped addresses.
        unsafe {
            arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(first.wrapping_add(line * LINE_BYTES))
        };
    }
}

/// The last `count` terms of a block, fewer than a lane row, onto the accumulators in order.
///
/// Constant accumulator indices keep the lane row in registers through to the fold.
///
/// # Safety
/// As for [`block`], for `count` elements.
#[inline(always)]
unsafe fn tail<T: Avx2Lanes>(
    left: *const T,
    right: *const T,
    rest: (usize, [T::Vector; ACCUMULATORS]),
) -> [T::Vector; ACCUMULATORS] {
    let lanes = T::LANES;
    let (count, mut sums) = rest;

    // SAFETY: every load is below `count`; the masked loads read only the selected lanes.
    unsafe {
        for (index, sum) in sums.iter_mut().enumerate() {
            let at = index * lanes;
            if count >= at + lanes {
                *sum = T::fused(T::load(left.add(at)), T::load(right.add(at)), *sum);
            } else if count > at {
                let mask = T::head(count - at);
                let next = T::fused(
                    T::load_head(left.add(at), mask),
                    T::load_head(right.add(at), mask),
                    *sum,
                );
                // A masked-off lane would add `+0.0 * +0.0` and lose the sign of a `-0.0`.
                *sum = T::select(mask, next, *sum);
            }
        }

        sums
    }
}

/// One output's tree sum over `terms` adjacent elements of both operands.
///
/// # Safety
/// As for [`block`], for `terms` elements.
#[inline(always)]
unsafe fn row<T: Avx2Lanes + CanonicalFloat, const AHEAD: u8>(
    left: *const T,
    right: *const T,
    terms: usize,
) -> T {
    let size = block_terms::<T>();

    // SAFETY: the blocks partition the caller's `terms` elements.
    unsafe {
        if terms <= size {
            return block::<T, AHEAD>(left, right, terms);
        }

        let mut stack = [T::ZERO; STACK];
        let mut occupied = 0u64;
        let mut term = 0usize;

        while term < terms {
            let count = (terms - term).min(size);
            push(
                &mut stack,
                &mut occupied,
                block::<T, AHEAD>(left.add(term), right.add(term), count),
            );
            term += count;
        }

        finish(&stack, occupied)
    }
}

/// Writes the tree sums of the run's first `count` rows to adjacent slots at `sums`.
///
/// # Safety
/// AVX2 and FMA3 are present. Every row and the right vector hold `terms` adjacent
/// initialized elements, and `sums` has room for `count` elements nothing else touches.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn rows<T: Avx2Lanes + CanonicalFloat>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    // SAFETY: the caller proved every row; a short run is at most one lane row of terms.
    unsafe {
        if run.terms <= ACCUMULATORS * T::LANES {
            short(run, sums, count);
            return;
        }

        match run.ahead {
            Ahead::None => long::<T, { Ahead::None as u8 }>(run, sums, count),
            Ahead::Left => long::<T, { Ahead::Left as u8 }>(run, sums, count),
            Ahead::Both => long::<T, { Ahead::Both as u8 }>(run, sums, count),
        }
    }
}

/// Rows of more than one lane row of terms.
///
/// # Safety
/// As for [`rows`].
#[target_feature(enable = "avx2,fma")]
unsafe fn long<T: Avx2Lanes + CanonicalFloat, const AHEAD: u8>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    for index in 0..count {
        // SAFETY: the caller proved every row and output.
        unsafe {
            let left = run.left.byte_offset(index as isize * run.left_row);
            sums.add(index)
                .write(row::<T, AHEAD>(left, run.right, run.terms));
        }
    }
}

/// The right vector of rows no longer than one lane row, held in registers.
struct ShortRight<T: Avx2Lanes> {
    vectors: [T::Vector; ACCUMULATORS],
    /// Lanes of the last vector when it is partial.
    mask: T::Mask,
}

/// One row of `FULL` whole vectors and, with `PART`, one partial vector.
///
/// Every lane holds at most one term, so the leaf is one FMA per vector onto its start.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller. The row holds the terms `right` was loaded for.
#[inline(always)]
unsafe fn short_row<T: Avx2Lanes, const FULL: usize, const PART: bool>(
    left: *const T,
    right: &ShortRight<T>,
) -> T {
    // SAFETY: the caller proved the row; the masked load reads only the selected lanes.
    unsafe {
        let mut sums = started::<T>();

        for (index, sum) in sums.iter_mut().enumerate().take(FULL) {
            *sum = T::fused(
                T::load(left.add(index * T::LANES)),
                right.vectors[index],
                *sum,
            );
        }
        if PART {
            sums[FULL] = T::fused(
                T::load_head(left.add(FULL * T::LANES), right.mask),
                right.vectors[FULL],
                sums[FULL],
            );
        }

        fold_accumulators(sums)
    }
}

/// Rows of `FULL * LANES` terms plus, with `PART`, a partial vector.
///
/// # Safety
/// As for [`rows`]; `run.terms` has `FULL` whole vectors and a partial one exactly when
/// `PART`.
#[target_feature(enable = "avx2,fma")]
unsafe fn short_rows<T: Avx2Lanes, const FULL: usize, const PART: bool>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    // SAFETY: the caller proved the rows and the right vector for `run.terms` elements.
    unsafe {
        let partial = run.terms - FULL * T::LANES;
        let mask = T::head(if PART { partial } else { T::LANES });
        let mut right = ShortRight::<T> {
            vectors: [T::zero(); ACCUMULATORS],
            mask,
        };

        for (index, vector) in right.vectors.iter_mut().enumerate().take(FULL) {
            *vector = T::load(run.right.add(index * T::LANES));
        }
        if PART {
            // Unselected lanes hold `-0.0`: their product with the row's `+0.0` is `-0.0`,
            // so the lane stays the identity.
            right.vectors[FULL] = T::select(
                mask,
                T::load_head(run.right.add(FULL * T::LANES), mask),
                T::identity(),
            );
        }

        for index in 0..count {
            let left = run.left.byte_offset(index as isize * run.left_row);
            sums.add(index)
                .write(short_row::<T, FULL, PART>(left, &right));
        }
    }
}

/// Rows of at most one lane row of terms, through the body compiled for their length.
///
/// # Safety
/// As for [`rows`]; `run.terms` is in `1..=ACCUMULATORS * LANES`.
#[target_feature(enable = "avx2,fma")]
unsafe fn short<T: Avx2Lanes>(run: &ColumnRows<T>, sums: *mut T, count: usize) {
    let whole = run.terms / T::LANES;
    let partial = !run.terms.is_multiple_of(T::LANES);

    macro_rules! lengths {
        ($($full:literal),*) => {
            match (whole, partial) {
                $(
                    // SAFETY: the arm's constants are this run's vector counts.
                    ($full, false) => unsafe {
                        short_rows::<T, $full, false>(run, sums, count)
                    },
                    // SAFETY: as above.
                    ($full, true) => unsafe { short_rows::<T, $full, true>(run, sums, count) },
                )*
                // SAFETY: a full lane row is eight whole vectors.
                _ => unsafe { short_rows::<T, ACCUMULATORS, false>(run, sums, count) },
            }
        };
    }

    lengths!(0, 1, 2, 3, 4, 5, 6, 7)
}

/// Copies `count` elements `source.1` bytes apart to adjacent slots at `dest`.
///
/// # Safety
/// The strided elements are initialized and `dest` has room for `count`.
#[inline(always)]
unsafe fn gather<T: Copy>(source: (*const T, isize), dest: *mut T, count: usize) {
    let (first, stride) = source;

    for index in 0..count {
        // SAFETY: the caller proved both spans.
        unsafe {
            dest.add(index)
                .write(first.byte_offset(index as isize * stride).read());
        }
    }
}

/// Adjacent copies of one block of each operand.
struct Gathered<T> {
    left: [MaybeUninit<T>; GATHERED],
    right: [MaybeUninit<T>; GATHERED],
}

impl<T: Copy> Gathered<T> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            left: [MaybeUninit::uninit(); GATHERED],
            right: [MaybeUninit::uninit(); GATHERED],
        }
    }
}

/// [`rows`] for operands whose K terms are not all adjacent.
///
/// Strided terms are gathered one block at a time and the same leaf runs on the copy, so
/// the bits match [`rows`]. A right block is gathered once for a group of rows.
///
/// # Safety
/// AVX2 and FMA3 are present. Every row and the right vector hold `terms` initialized
/// elements at the run's strides.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn rows_gathered<T: Avx2Lanes + CanonicalFloat>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    // SAFETY: each group is a run of the caller's rows and outputs.
    unsafe {
        if run.terms <= block_terms::<T>() {
            one_block(run, sums, count);
            return;
        }

        let mut first = 0usize;
        while first < count {
            let group = (count - first).min(GROUP);
            let left = run.left.byte_offset(first as isize * run.left_row);
            many_blocks(&ColumnRows { left, ..*run }, sums.add(first), group);
            first += group;
        }
    }
}

/// Rows of at most one block of terms.
///
/// # Safety
/// As for [`rows_gathered`]; `run.terms` is at most a block.
#[target_feature(enable = "avx2,fma")]
unsafe fn one_block<T: Avx2Lanes + CanonicalFloat>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    let size = size_of::<T>() as isize;
    let mut copy = Gathered::<T>::new();

    // SAFETY: a block fits the copies; each gather reads the caller's `terms` elements.
    unsafe {
        let right = if run.right_term == size || run.terms == 1 {
            run.right
        } else {
            let dest = copy.right.as_mut_ptr().cast::<T>();
            gather((run.right, run.right_term), dest, run.terms);
            dest.cast_const()
        };

        if run.left_term == size || run.terms == 1 {
            let adjacent = ColumnRows {
                right,
                right_term: size,
                left_term: size,
                ..*run
            };
            rows(&adjacent, sums, count);
            return;
        }

        let left = copy.left.as_mut_ptr().cast::<T>();
        for index in 0..count {
            let source = run.left.byte_offset(index as isize * run.left_row);
            gather((source, run.left_term), left, run.terms);
            sums.add(index).write(block::<T, { Ahead::None as u8 }>(
                left.cast_const(),
                right,
                run.terms,
            ));
        }
    }
}

/// At most [`GROUP`] rows of more than one block, block by block.
///
/// # Safety
/// As for [`rows_gathered`]; `rows` is at most [`GROUP`].
#[target_feature(enable = "avx2,fma")]
unsafe fn many_blocks<T: Avx2Lanes + CanonicalFloat>(
    run: &ColumnRows<T>,
    sums: *mut T,
    rows: usize,
) {
    let size = size_of::<T>() as isize;
    let mut copy = Gathered::<T>::new();
    let mut stacks = [[T::ZERO; STACK]; GROUP];
    let mut occupied = [0u64; GROUP];
    let mut term = 0usize;

    // SAFETY: each block is inside the caller's `terms` elements and fits the copies; the
    // group's outputs are the caller's.
    unsafe {
        while term < run.terms {
            let count = (run.terms - term).min(block_terms::<T>());
            let source = run.right.byte_offset(term as isize * run.right_term);
            let right = if run.right_term == size {
                source
            } else {
                let dest = copy.right.as_mut_ptr().cast::<T>();
                gather((source, run.right_term), dest, count);
                dest.cast_const()
            };

            for index in 0..rows {
                let source = run
                    .left
                    .byte_offset(index as isize * run.left_row + term as isize * run.left_term);
                let left = if run.left_term == size {
                    source
                } else {
                    let dest = copy.left.as_mut_ptr().cast::<T>();
                    gather((source, run.left_term), dest, count);
                    dest.cast_const()
                };
                push(
                    &mut stacks[index],
                    &mut occupied[index],
                    block::<T, { Ahead::None as u8 }>(left, right, count),
                );
            }

            term += count;
        }

        for index in 0..rows {
            sums.add(index)
                .write(finish(&stacks[index], occupied[index]));
        }
    }
}
