//! AVX2+FMA one-column contraction for a left operand whose K terms are not adjacent but
//! whose outputs are: a transposed matrix.
//!
//! Reading such an operand a row at a time strides across cache lines, so a vector's lanes
//! are a group of adjacent outputs here and each K term is one broadcast and one FMA per
//! vector. The result is the same tree as the row leaf: within a block, one lane's fused
//! chain runs to completion over the group before the next lane starts, so the group's
//! partial sums stay in L1 and every element of the operand is read once. Lanes are taken
//! in bit-reversed order, which makes a binary counter over finished lanes the fold by
//! halves.
//!
//! Adjacent outputs of one K term each, a vector scaled by one element, are the same
//! reading with nothing to fold ([`single_term`]).

use std::mem::MaybeUninit;

use super::column_avx2::ACCUMULATORS;
use super::lanes_avx2::Avx2Lanes;
use crate::ops::matmul::column::{ColumnRows, block_terms};

/// Vectors of adjacent outputs summed in one pass over a block. Sixty-four keep a lane's
/// partial sums in two kilobytes while each K term is read as a long sequential run.
const GROUP_VECTORS: usize = 64;

/// Counter slots a block's lanes need: one per fold level and the finished block.
const FOLD_LEVELS: usize = 7;

/// Vectors the block counter may hold. A product of many blocks narrows its group to fit.
const COUNTER_VECTORS: usize = 768;

/// K terms fused per pass over a group. More streams collide in L1 when the term stride is
/// a multiple of the page size.
const STREAMS: usize = 4;

/// One group of adjacent outputs.
struct Group<T: Avx2Lanes> {
    vectors: usize,
    /// Lanes of the last vector.
    tail: T::Mask,
}

/// Partial sums of one group. Nothing is read before it is written.
struct Scratch<T: Avx2Lanes> {
    lane: [MaybeUninit<T::Vector>; GROUP_VECTORS],
    fold: [MaybeUninit<T::Vector>; FOLD_LEVELS * GROUP_VECTORS],
    counter: [MaybeUninit<T::Vector>; COUNTER_VECTORS],
}

/// A few K terms of one lane: where each starts in the left operand, and its right element
/// in every lane.
struct Terms<T: Avx2Lanes, const COUNT: usize> {
    rows: [*const T; COUNT],
    scales: [T::Vector; COUNT],
}

/// Writes the tree sums of `count` outputs to adjacent slots at `sums`, from the run's first
/// output.
///
/// # Safety
/// AVX2 and FMA3 are present. `run.left_row` is the element size, every K term holds
/// `count` adjacent initialized elements, the right vector holds `terms`, and `sums` has
/// room for `count` elements nothing else touches.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn across<T: Avx2Lanes>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    let blocks = run.terms.div_ceil(block_terms::<T>());
    let levels = (usize::BITS - blocks.leading_zeros()) as usize;
    let width = GROUP_VECTORS.min(COUNTER_VECTORS / levels) * T::LANES;
    let mut first = 0usize;

    while first < count {
        let group = (count - first).min(width);
        // SAFETY: the group's outputs are inside the caller's run.
        unsafe {
            let left = run.left.add(first);
            group_sums(&ColumnRows { left, ..*run }, sums.add(first), group);
        }
        first += group;
    }
}

/// Writes the tree sums of `count` adjacent outputs that have one K term each: a vector
/// scaled by one element, as the gradients of a dot product are.
///
/// A one-term tree is its term fused onto `+0.0`; every other lane and block is absent.
///
/// # Safety
/// AVX2 and FMA3 are present. `run.terms` is one, `run.left_row` is the element size, the
/// left operand holds `count` adjacent initialized elements, the right operand holds one,
/// and `sums` has room for `count` elements nothing else touches.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn single_term<T: Avx2Lanes>(
    run: &ColumnRows<T>,
    sums: *mut T,
    count: usize,
) {
    let lanes = T::LANES;
    let round = 4 * lanes;
    let mut done = 0usize;

    // SAFETY: every load and store is inside the `count` outputs; the last is masked.
    unsafe {
        let scale = T::broadcast(run.right);
        let zero = T::zero();
        let term = |index: usize| T::fused(T::load(run.left.add(index)), scale, zero);

        while done + round <= count {
            let values = [
                term(done),
                term(done + lanes),
                term(done + 2 * lanes),
                term(done + 3 * lanes),
            ];
            for (slot, value) in values.into_iter().enumerate() {
                T::store(sums.add(done + slot * lanes), value);
            }
            done += round;
        }

        while done + lanes <= count {
            T::store(sums.add(done), term(done));
            done += lanes;
        }

        if done < count {
            let head = T::head(count - done);
            let value = T::fused(T::load_head(run.left.add(done), head), scale, zero);
            T::store_head(sums.add(done), head, value);
        }
    }
}

/// All K terms of one group.
///
/// # Safety
/// As for [`across`]; the group's blocks fit the counter.
#[target_feature(enable = "avx2,fma")]
unsafe fn group_sums<T: Avx2Lanes>(run: &ColumnRows<T>, sums: *mut T, outputs: usize) {
    let lanes = T::LANES;
    let vectors = outputs.div_ceil(lanes);
    let size = block_terms::<T>();
    let mut scratch = Scratch::<T> {
        lane: [MaybeUninit::uninit(); GROUP_VECTORS],
        fold: [MaybeUninit::uninit(); FOLD_LEVELS * GROUP_VECTORS],
        counter: [MaybeUninit::uninit(); COUNTER_VECTORS],
    };
    let counter = scratch.counter.as_mut_ptr().cast::<T::Vector>();
    let mut done = 0usize;

    // SAFETY: every block is inside the caller's terms; counter slot `s` is written before
    // bit `s` of `done` is set and read only while it is.
    unsafe {
        let group = Group::<T> {
            vectors,
            tail: T::head(outputs - (vectors - 1) * lanes),
        };

        while done * size < run.terms {
            let first = done * size;
            let count = (run.terms - first).min(size);
            let block = ColumnRows {
                left: run.left.byte_offset(first as isize * run.left_term),
                right: run.right.byte_offset(first as isize * run.right_term),
                terms: count,
                ..*run
            };
            let sum = block_sums(&block, &group, &mut scratch);

            // The counter after `done` pushes holds exactly the set bits of `done`.
            let carries = done.trailing_ones() as usize;
            for index in 0..vectors {
                let mut value = sum.add(index).read();
                for slot in 0..carries {
                    value = T::add(value, counter.add(slot * vectors + index).read());
                }
                counter.add(carries * vectors + index).write(value);
            }
            done += 1;
        }

        let lowest = done.trailing_zeros() as usize;
        for index in 0..vectors {
            let mut value = counter.add(lowest * vectors + index).read();
            let mut higher = done & !(1usize << lowest);
            while higher != 0 {
                let slot = higher.trailing_zeros() as usize;
                value = T::add(value, counter.add(slot * vectors + index).read());
                higher &= higher - 1;
            }

            let dest = sums.add(index * lanes);
            if index + 1 == vectors {
                T::store_head(dest, group.tail, value);
            } else {
                T::store(dest, value);
            }
        }
    }
}

/// `index` with its low `bits` bits reversed.
#[inline(always)]
fn reversed(index: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        index.reverse_bits() >> (usize::BITS - bits)
    }
}

/// One block's tree sum for a group; the result is `group.vectors` vectors at the returned
/// pointer, inside `scratch`.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller. `run` is one block of the group's terms.
#[inline(always)]
unsafe fn block_sums<T: Avx2Lanes>(
    run: &ColumnRows<T>,
    group: &Group<T>,
    scratch: &mut Scratch<T>,
) -> *const T::Vector {
    let width = ACCUMULATORS * T::LANES;
    let vectors = group.vectors;
    // Lanes past the block's last term are `-0.0`, which a sum is unchanged by: the fold
    // needs them only up to the next power of two.
    let present = run.terms.min(width).next_power_of_two();
    let bits = present.trailing_zeros();
    let lane = scratch.lane.as_mut_ptr().cast::<T::Vector>();
    let fold = scratch.fold.as_mut_ptr().cast::<T::Vector>();

    // SAFETY: fold level `s` is written by the lane that clears the levels below it before
    // any later lane reads it; all indices are below the scratch extents.
    unsafe {
        for index in 0..present {
            // An even lane index starts a new pair, so its chain lands in level zero.
            let levels = index.trailing_ones() as usize;
            let dest = if levels == 0 { fold } else { lane };
            let first = reversed(index, bits);

            if first < run.terms {
                lane_chain(run, first, (dest, group));
            } else {
                for slot in 0..vectors {
                    dest.add(slot).write(T::identity());
                }
            }

            if levels != 0 {
                for slot in 0..vectors {
                    let mut value = lane.add(slot).read();
                    for level in 0..levels {
                        value = T::add(fold.add(level * vectors + slot).read(), value);
                    }
                    fold.add(levels * vectors + slot).write(value);
                }
            }
        }

        fold.add(bits as usize * vectors).cast_const()
    }
}

/// One lane's fused chain for a group: the block's terms `first, first + width, ..`.
///
/// # Safety
/// As for [`block_sums`]; `sums.0` has room for the group's vectors.
#[inline(always)]
unsafe fn lane_chain<T: Avx2Lanes>(
    run: &ColumnRows<T>,
    first: usize,
    sums: (*mut T::Vector, &Group<T>),
) {
    let step = ACCUMULATORS * T::LANES;
    let (dest, group) = sums;

    // SAFETY: every term read is below `run.terms`.
    unsafe {
        let row = |term: usize| run.left.byte_offset(term as isize * run.left_term);
        let scale =
            |term: usize| T::broadcast(run.right.byte_offset(term as isize * run.right_term));

        // Lane zero starts from `+0.0`, as a chain does; the others from the identity.
        let start = if first == 0 { T::zero() } else { T::identity() };
        for slot in 0..group.vectors {
            dest.add(slot).write(start);
        }

        let mut term = first;
        while term + (STREAMS - 1) * step < run.terms {
            let terms = Terms::<T, STREAMS> {
                rows: std::array::from_fn(|stream| row(term + stream * step)),
                scales: std::array::from_fn(|stream| scale(term + stream * step)),
            };
            pass(&terms, group, dest);
            term += STREAMS * step;
        }

        while term < run.terms {
            let terms = Terms::<T, 1> {
                rows: [row(term)],
                scales: [scale(term)],
            };
            pass(&terms, group, dest);
            term += step;
        }
    }
}

/// Fuses `COUNT` terms onto every vector of a group's lane sums.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller. Each term holds the group's outputs and `sums`
/// holds its initialized vectors.
#[inline(always)]
unsafe fn pass<T: Avx2Lanes, const COUNT: usize>(
    terms: &Terms<T, COUNT>,
    group: &Group<T>,
    sums: *mut T::Vector,
) {
    let last = group.vectors - 1;

    // SAFETY: whole vectors are inside the group; the last load is masked to its outputs.
    unsafe {
        for slot in 0..last {
            let mut sum = sums.add(slot).read();
            for (source, &factor) in terms.rows.iter().zip(&terms.scales) {
                sum = T::fused(T::load(source.add(slot * T::LANES)), factor, sum);
            }
            sums.add(slot).write(sum);
        }

        let mut sum = sums.add(last).read();
        for (source, &factor) in terms.rows.iter().zip(&terms.scales) {
            let value = T::load_head(source.add(last * T::LANES), group.tail);
            sum = T::fused(value, factor, sum);
        }
        sums.add(last).write(sum);
    }
}
