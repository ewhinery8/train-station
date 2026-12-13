//! Typed canonical leaves. Half lanes widen while loading; no conversion tensor.

use std::marker::PhantomData;

use crate::layout::Layout;
use crate::ops::shared::canonical::{CanonicalFloat, logical_offset, reduce_blocks};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::row_walk::RowSource;
use crate::ops::shared::simd::Isa;

use super::element::{NormFloat, NormStorage};

pub(super) struct NormRow<'a, S: NormStorage> {
    source: RowSource<'a>,
    row: usize,
    packed: Option<usize>,
    storage: PhantomData<S>,
}

impl<'a, S: NormStorage> NormRow<'a, S> {
    pub(super) fn new(source: RowSource<'a>, row: usize) -> Self {
        let packed = (source.plan.reduced_extent() != 0
            && source.plan.packed_suffix(source.layout))
        .then(|| source.plan.element_offset(source.layout, (row, 0)));

        Self {
            source,
            row,
            packed,
            storage: PhantomData,
        }
    }

    #[inline]
    pub(super) const fn extent(&self) -> usize {
        self.source.plan.reduced_extent()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(super) const fn row(&self) -> usize {
        self.row
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(super) const fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(super) const fn source(&self) -> RowSource<'a> {
        self.source
    }

    #[inline(always)]
    pub(super) fn read(&self, step: usize) -> S::Accumulator {
        let offset = self.packed.map_or_else(
            || {
                self.source
                    .plan
                    .element_offset(self.source.layout, (self.row, step))
            },
            |base| base + step * size_of::<S>(),
        );

        // SAFETY: the caller visits initialized logical elements of this live row.
        unsafe { self.source.ptr.add(offset).cast::<S>().read_unaligned() }.widen()
    }

    pub(super) fn sum(&self, order: f32, isa: Option<Isa>) -> S::Accumulator {
        let blocks = self.extent().div_ceil(S::Accumulator::BLOCK);
        reduce_blocks((0, blocks), |block| self.block(block, (order, isa)))
    }

    fn block(&self, block: usize, (order, isa): (f32, Option<Isa>)) -> S::Accumulator {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        match isa {
            // SAFETY: the kernel's host gate established the requested ISA.
            Some(Isa::Sse) => return unsafe { block_sse(self, block, order) },
            // SAFETY: the kernel's host gate established the requested ISA.
            Some(Isa::Avx2) => return unsafe { block_avx2(self, block, order) },
            // SAFETY: the kernel's host gate established the requested ISA.
            Some(Isa::Avx512) => return unsafe { block_avx512(self, block, order) },
            None => {}
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = isa;

        let mut lanes = [S::Accumulator::ZERO; 64];
        let start = block * S::Accumulator::BLOCK;
        let limit = self.extent().min(start + S::Accumulator::BLOCK);

        for step in start..limit {
            let slot = (step - start) % S::Accumulator::LANES;
            lanes[slot] = lanes[slot] + map(self.read(step), order);
        }

        fold(&mut lanes)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn load<L: LaneOps<Elem = S::Accumulator>>(&self, step: usize) -> L {
        if size_of::<S>() == size_of::<S::Accumulator>()
            && let Some(base) = self.packed
        {
            // SAFETY: native storage equals the accumulator type; the caller
            // loads only complete vectors inside the initialized packed row.
            return unsafe {
                L::load(self.source.ptr.add(base).cast::<S::Accumulator>().add(step))
            };
        }

        let mut values = [S::Accumulator::ZERO; 16];
        for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            *value = self.read(step + lane);
        }

        // SAFETY: all register lanes are initialized in the local gather buffer.
        unsafe { L::load(values.as_ptr()) }
    }
}

#[inline(always)]
fn map<F: NormFloat>(value: F, order: f32) -> F {
    if order == 1.0 {
        value.abs()
    } else if order == 2.0 {
        value * value
    } else {
        value.abs().pow(F::order(order))
    }
}

#[inline]
fn fold<F: NormFloat>(lanes: &mut [F; 64]) -> F {
    let mut width = F::LANES / 2;
    while width != 0 {
        for index in 0..width {
            lanes[index] = lanes[index] + lanes[index + width];
        }
        width /= 2;
    }
    lanes[0]
}

/// # Safety
/// The host supports SSE2 and the row input remains live.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn block_sse<S: NormStorage>(
    row: &NormRow<'_, S>,
    block: usize,
    order: f32,
) -> S::Accumulator {
    block_lanes::<S, <S::Accumulator as LaneElement>::Sse, 16>(row, block, order)
}

/// # Safety
/// The host supports AVX2 and the row input remains live.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn block_avx2<S: NormStorage>(
    row: &NormRow<'_, S>,
    block: usize,
    order: f32,
) -> S::Accumulator {
    block_lanes::<S, <S::Accumulator as LaneElement>::Avx2, 8>(row, block, order)
}

/// # Safety
/// The host supports AVX-512F and the row input remains live.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn block_avx512<S: NormStorage>(
    row: &NormRow<'_, S>,
    block: usize,
    order: f32,
) -> S::Accumulator {
    block_lanes::<S, <S::Accumulator as LaneElement>::Avx512, 4>(row, block, order)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn block_lanes<S: NormStorage, L: LaneOps<Elem = S::Accumulator>, const REGISTERS: usize>(
    row: &NormRow<'_, S>,
    block: usize,
    order: f32,
) -> S::Accumulator {
    let mut accumulators = [L::splat(S::Accumulator::ZERO); REGISTERS];
    let start = block * S::Accumulator::BLOCK;
    let limit = row.extent().min(start + S::Accumulator::BLOCK);
    let mut cursor = start;

    while cursor + S::Accumulator::LANES <= limit {
        for (register, accumulator) in accumulators.iter_mut().enumerate() {
            let loaded = row.load::<L>(cursor + register * L::WIDTH);
            let mapped = if order == 1.0 {
                loaded.abs()
            } else if order == 2.0 {
                loaded.mul(loaded)
            } else {
                let mut values = [S::Accumulator::ZERO; 16];
                // SAFETY: the local array covers every supported register width.
                unsafe { loaded.store(values.as_mut_ptr()) };
                for value in values.iter_mut().take(L::WIDTH) {
                    *value = map(*value, order);
                }
                // SAFETY: each register lane is initialized.
                unsafe { L::load(values.as_ptr()) }
            };

            *accumulator = accumulator.add(mapped);
        }

        cursor += S::Accumulator::LANES;
    }

    let mut lanes = [S::Accumulator::ZERO; 64];
    for (register, accumulator) in accumulators.into_iter().enumerate() {
        // SAFETY: these disjoint registers partition the canonical lane row.
        unsafe { accumulator.store(lanes.as_mut_ptr().add(register * L::WIDTH)) };
    }

    while cursor < limit {
        let slot = (cursor - start) % S::Accumulator::LANES;
        lanes[slot] = lanes[slot] + map(row.read(cursor), order);
        cursor += 1;
    }

    fold(&mut lanes)
}

#[inline]
pub(super) fn read_layout<S: NormStorage>(
    pointer: *const u8,
    layout: &Layout,
    index: usize,
) -> S::Accumulator {
    // SAFETY: index belongs to the realized layout, with its actual byte offset and strides.
    unsafe {
        pointer
            .add(logical_offset(layout, index))
            .cast::<S>()
            .read_unaligned()
    }
    .widen()
}

#[derive(Clone, Copy)]
pub(super) struct NormOutput(*mut u8);

// SAFETY: the exclusive output lease outlives the joined workers.
unsafe impl Send for NormOutput {}
// SAFETY: workers write disjoint logical output slots.
unsafe impl Sync for NormOutput {}

impl NormOutput {
    #[inline]
    pub(super) const fn new(pointer: *mut u8) -> Self {
        Self(pointer)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(super) const fn pointer(self) -> *mut u8 {
        self.0
    }

    #[inline]
    pub(super) fn store<S: NormStorage>(
        &self,
        (base, index): (usize, usize),
        value: S::Accumulator,
    ) {
        // SAFETY: the caller owns this contiguous output slot of the matching storage type.
        unsafe {
            self.0
                .add(base)
                .cast::<S>()
                .add(index)
                .write_unaligned(S::narrow(value))
        };
    }
}
