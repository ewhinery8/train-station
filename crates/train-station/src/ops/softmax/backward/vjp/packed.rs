//! Unit-stride dot and multiply-subtract. Feature entry points stay outlined so
//! the block tree in `reduce_blocks` does not carry the lane intrinsics.

use std::marker::PhantomData;

use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::simd::Isa;

use super::{Factors, fold, gradient};
use crate::ops::softmax::kernels::float::{Exponential, RowFloat, RowStorage, read, write};

pub(super) struct Work<S: RowStorage> {
    pub(super) seed: *const S,
    pub(super) value: *const S,
    pub(super) destination: *mut S,
    pub(super) extent: usize,
    pub(super) norm: Option<(S::Float, S::Float)>,
    pub(super) marker: PhantomData<S>,
}

#[derive(Clone, Copy)]
struct Leaf<S> {
    seed: *const S,
    value: *const S,
    extent: usize,
    block: usize,
    marker: PhantomData<S>,
}

struct Store<S: RowStorage> {
    seed: *const S,
    value: *const S,
    destination: *mut S,
    extent: usize,
    dot: S::Float,
    norm: Option<(S::Float, S::Float)>,
}

/// # Safety
/// `work` covers `extent` initialized inputs and exclusive outputs, and `isa` is legal here.
pub(super) unsafe fn apply<S: RowStorage, const LOG: bool>(isa: Isa, work: Work<S>) {
    let _ = work.marker;
    let dot = reduce_blocks((0, work.extent.div_ceil(S::Float::BLOCK)), |block| {
        // SAFETY: this block is a subspan of the packed row, and `isa` is enabled on this host.
        unsafe {
            dot_isa::<S, LOG>(
                isa,
                Leaf {
                    seed: work.seed,
                    value: work.value,
                    extent: work.extent,
                    block,
                    marker: PhantomData::<S>,
                },
            )
        }
    });

    // SAFETY: the destination row is exclusive and `isa` stays enabled.
    unsafe {
        write_isa::<S, LOG>(
            isa,
            Store {
                seed: work.seed,
                value: work.value,
                destination: work.destination,
                extent: work.extent,
                dot,
                norm: work.norm,
            },
        );
    }
}

/// # Safety
/// The leaf is inside an initialized packed row, and `isa` is enabled on this host.
unsafe fn dot_isa<S: RowStorage, const LOG: bool>(isa: Isa, leaf: Leaf<S>) -> S::Float {
    // SAFETY: each arm's target features are the ones `isa` names.
    unsafe {
        match isa {
            Isa::Sse => sse_dot::<S, LOG>(leaf),
            Isa::Avx2 => avx2_dot::<S, LOG>(leaf),
            Isa::Avx512 => avx512_dot::<S, LOG>(leaf),
        }
    }
}

/// # Safety
/// The store covers an exclusive packed row, and `isa` is enabled on this host.
unsafe fn write_isa<S: RowStorage, const LOG: bool>(isa: Isa, store: Store<S>) {
    // SAFETY: each arm's target features are the ones `isa` names.
    unsafe {
        match isa {
            Isa::Sse => sse_write::<S, LOG>(store),
            Isa::Avx2 => avx2_write::<S, LOG>(store),
            Isa::Avx512 => avx512_write::<S, LOG>(store),
        }
    }
}

macro_rules! isa_row {
    ($dot:ident, $write:ident, $feature:literal, $lanes:ident, $registers:expr) => {
        /// # Safety
        /// `leaf` is one block of an initialized packed row, and the host has these features.
        #[target_feature(enable = $feature)]
        #[inline(never)]
        unsafe fn $dot<S: RowStorage, const LOG: bool>(leaf: Leaf<S>) -> S::Float {
            // SAFETY: the caller proved this block and the target features.
            unsafe { dot_block::<S, <S::Float as LaneElement>::$lanes, $registers, LOG>(leaf) }
        }

        /// # Safety
        /// `store` covers an exclusive packed row, and the host has these features.
        #[target_feature(enable = $feature)]
        #[inline(never)]
        unsafe fn $write<S: RowStorage, const LOG: bool>(store: Store<S>) {
            // SAFETY: the caller proved the destination span and the target features.
            unsafe { write_lanes::<S, <S::Float as LaneElement>::$lanes, LOG>(store) }
        }
    };
}

isa_row!(sse_dot, sse_write, "sse2", Sse, 16);
isa_row!(avx2_dot, avx2_write, "avx2,fma", Avx2, 8);
isa_row!(avx512_dot, avx512_write, "avx512f", Avx512, 4);

/// # Safety
/// The leaf covers this block's initialized elements, the host supports `L`, and
/// `REGISTERS * L::WIDTH` is `S::Float::LANES`.
#[inline(always)]
unsafe fn dot_block<S, L, const REGISTERS: usize, const LOG: bool>(leaf: Leaf<S>) -> S::Float
where
    S: RowStorage,
    L: LaneOps<Elem = S::Float>,
{
    const {
        assert!(REGISTERS * L::WIDTH == S::Float::LANES);
    }
    let _ = leaf.marker;
    let start = leaf.block * S::Float::BLOCK;
    let limit = leaf.extent.min(start + S::Float::BLOCK);
    let mut sums = [L::splat(S::Float::ZERO); REGISTERS];
    let mut index = start;

    while index + S::Float::LANES <= limit {
        for (register, sum) in sums.iter_mut().enumerate() {
            let at = index + register * L::WIDTH;
            // SAFETY: `at` starts a full register inside this initialized block.
            *sum = sum.add(unsafe { term::<S, L, LOG>(leaf, at) });
        }
        index += S::Float::LANES;
    }

    let mut lanes = [S::Float::ZERO; 64];
    for (register, sum) in sums.iter_mut().enumerate() {
        let position = index + register * L::WIDTH;
        if position + L::WIDTH <= limit {
            // SAFETY: the partial group is still inside the initialized block.
            *sum = sum.add(unsafe { term::<S, L, LOG>(leaf, position) });
        }
        // SAFETY: the lane row has room for every register of this canonical width.
        unsafe { sum.store(lanes.as_mut_ptr().add(register * L::WIDTH)) };
    }

    let tail = index + (limit - index) / L::WIDTH * L::WIDTH;
    for position in tail..limit {
        let lane = (position - start) % S::Float::LANES;
        lanes[lane] = lanes[lane] + scalar_term::<S, LOG>(leaf, position);
    }

    fold::<S::Float>(&mut lanes)
}

/// # Safety
/// `index` starts `L::WIDTH` initialized elements and the host supports `L`.
#[inline(always)]
unsafe fn term<S, L, const LOG: bool>(leaf: Leaf<S>, index: usize) -> L
where
    S: RowStorage,
    L: LaneOps<Elem = S::Float>,
{
    // SAFETY: the caller proved this register lies in the initialized row.
    let seed = unsafe { S::load::<L>(leaf.seed.add(index)) };

    if LOG {
        seed
    } else {
        // SAFETY: the value row has the same initialized register.
        let value = unsafe { S::load::<L>(leaf.value.add(index)) };
        seed.mul(value)
    }
}

fn scalar_term<S: RowStorage, const LOG: bool>(leaf: Leaf<S>, index: usize) -> S::Float {
    let bytes = index * size_of::<S>();
    let seed = read::<S>(leaf.seed.cast(), bytes);
    if LOG {
        seed
    } else {
        seed * read::<S>(leaf.value.cast(), bytes)
    }
}

/// # Safety
/// The store covers `extent` initialized inputs and exclusive outputs, and the host supports `L`.
#[inline(always)]
unsafe fn write_lanes<S, L, const LOG: bool>(store: Store<S>)
where
    S: RowStorage,
    L: LaneOps<Elem = S::Float>,
{
    let mut index = 0;
    while index + L::WIDTH <= store.extent {
        // SAFETY: both loads and the store are full registers inside the row.
        unsafe {
            let seed = S::load::<L>(store.seed.add(index));
            let value = S::load::<L>(store.value.add(index));
            S::store(
                store.destination.add(index),
                gradient_lanes::<L, LOG>(
                    seed,
                    value,
                    Scale {
                        dot: store.dot,
                        norm: store.norm,
                    },
                ),
            );
        }
        index += L::WIDTH;
    }

    for position in index..store.extent {
        let bytes = position * size_of::<S>();
        write::<S>(
            store.destination.cast(),
            bytes,
            gradient::<S, LOG>(Factors {
                seed: read::<S>(store.seed.cast(), bytes),
                value: read::<S>(store.value.cast(), bytes),
                dot: store.dot,
                norm: store.norm,
            }),
        );
    }
}

struct Scale<F> {
    dot: F,
    norm: Option<(F, F)>,
}

#[inline(always)]
fn gradient_lanes<L: LaneOps, const LOG: bool>(seed: L, value: L, scale: Scale<L::Elem>) -> L
where
    L::Elem: RowFloat,
{
    let Scale { dot, norm } = scale;
    let dot = L::splat(dot);

    if LOG {
        let projected = match norm {
            Some((maximum, shift)) if maximum.is_finite() => {
                value.sub(L::splat(maximum)).sub(L::splat(shift))
            }
            Some(_) => L::splat(L::Elem::NAN),
            None => value,
        };
        seed.sub(L::run_unary(Exponential, projected).mul(dot))
    } else {
        value.mul(seed.sub(dot))
    }
}
