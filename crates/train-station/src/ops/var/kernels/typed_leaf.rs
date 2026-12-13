//! The mapped row tree, instantiated for F64 lanes or widened half storage.

use crate::ops::shared::canonical::{CanonicalFloat, LANES, reduce_blocks};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::row_walk::RowSource;
use crate::ops::shared::simd::Isa;
use crate::ops::var::storage::{MomentFloat, MomentStorage};

pub(in crate::ops::var) struct MomentRow<'a, E> {
    source: RowSource<'a>,
    row: usize,
    packed: Option<*const E>,
    isa: Option<Isa>,
}

impl<'a, E: MomentStorage> MomentRow<'a, E> {
    pub(in crate::ops::var) fn new(source: RowSource<'a>, row: usize, isa: Option<Isa>) -> Self {
        let packed = (source.plan.reduced_extent() != 0
            && source.plan.packed_suffix(source.layout))
        .then(|| {
            let offset = source.plan.element_offset(source.layout, (row, 0));
            // SAFETY: a nonempty packed row belongs to the live input lease.
            unsafe { source.ptr.add(offset).cast::<E>() }
        });
        Self {
            source,
            row,
            packed,
            isa,
        }
    }

    #[inline]
    pub(in crate::ops::var) const fn row(&self) -> usize {
        self.row
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(in crate::ops::var) const fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    #[inline]
    pub(in crate::ops::var) const fn source(&self) -> RowSource<'a> {
        self.source
    }

    #[inline]
    pub(in crate::ops::var) fn read(&self, step: usize) -> E::Float {
        let pointer = if let Some(pointer) = self.packed {
            // SAFETY: the caller reads a logical element within this packed row.
            unsafe { pointer.add(step) }
        } else {
            let offset = self
                .source
                .plan
                .element_offset(self.source.layout, (self.row, step));
            // SAFETY: Reduction maps this logical step into the live input layout.
            unsafe { self.source.ptr.add(offset).cast::<E>() }
        };

        // SAFETY: either address is an initialized element of this row.
        unsafe { pointer.read_unaligned() }.expand()
    }

    pub(in crate::ops::var) fn mean(&self) -> E::Float {
        E::Float::from_f64(self.sum(None).to_f64() / self.source.plan.reduced_extent() as f64)
    }

    pub(in crate::ops::var) fn sum(&self, mean: Option<E::Float>) -> E::Float {
        let block_size = E::Float::LANES * 16;
        let blocks = self.source.plan.reduced_extent().div_ceil(block_size);
        reduce_blocks((0, blocks), |block| self.block(block, mean))
    }

    fn block(&self, block: usize, mean: Option<E::Float>) -> E::Float {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        match self.isa {
            // SAFETY: the kernel support gate established SSE2 availability.
            Some(Isa::Sse) => return unsafe { row_sse(self, block, mean) },
            // SAFETY: the kernel support gate established AVX2 availability.
            Some(Isa::Avx2) => return unsafe { row_avx2(self, block, mean) },
            // SAFETY: the kernel support gate established AVX-512F availability.
            Some(Isa::Avx512) => return unsafe { row_avx512(self, block, mean) },
            None => {}
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = self.isa;

        let mut lanes = [E::Float::ZERO; LANES];
        let start = block * E::Float::LANES * 16;
        let limit = self
            .source
            .plan
            .reduced_extent()
            .min(start + E::Float::LANES * 16);

        for step in start..limit {
            let slot = (step - start) % E::Float::LANES;
            lanes[slot] = lanes[slot] + centered(self.read(step), mean);
        }

        fold(&mut lanes[..E::Float::LANES])
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    pub(in crate::ops::var) fn load<L: LaneOps<Elem = E::Float>>(&self, step: usize) -> L {
        if let Some(pointer) = self.packed {
            // SAFETY: row_lanes only loads complete initialized vectors of this row.
            return unsafe { E::load::<L>(pointer.add(step)) };
        }

        let mut values = [E::Float::ZERO; 16];
        for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            *value = self.read(step + lane);
        }

        // SAFETY: every lane of the gather buffer is initialized.
        unsafe { L::load(values.as_ptr()) }
    }
}

#[inline(always)]
fn centered<F: MomentFloat>(value: F, mean: Option<F>) -> F {
    mean.map_or(value, |mean| {
        let delta = value - mean;
        delta * delta
    })
}

#[inline]
fn fold<F: MomentFloat>(lanes: &mut [F]) -> F {
    let mut width = lanes.len() / 2;
    while width != 0 {
        for index in 0..width {
            lanes[index] = lanes[index] + lanes[index + width];
        }
        width /= 2;
    }

    lanes[0]
}

/// # Safety
/// The host supports SSE2 and the row's input lease is live.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn row_sse<E: MomentStorage>(
    row: &MomentRow<'_, E>,
    block: usize,
    mean: Option<E::Float>,
) -> E::Float {
    row_lanes::<E, <E::Float as LaneElement>::Sse, 16>(row, block, mean)
}

/// # Safety
/// The host supports AVX2 and the row's input lease is live.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn row_avx2<E: MomentStorage>(
    row: &MomentRow<'_, E>,
    block: usize,
    mean: Option<E::Float>,
) -> E::Float {
    row_lanes::<E, <E::Float as LaneElement>::Avx2, 8>(row, block, mean)
}

/// # Safety
/// The host supports AVX-512F and the row's input lease is live.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn row_avx512<E: MomentStorage>(
    row: &MomentRow<'_, E>,
    block: usize,
    mean: Option<E::Float>,
) -> E::Float {
    row_lanes::<E, <E::Float as LaneElement>::Avx512, 4>(row, block, mean)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn row_lanes<E: MomentStorage, L: LaneOps<Elem = E::Float>, const REGISTERS: usize>(
    row: &MomentRow<'_, E>,
    block: usize,
    mean: Option<E::Float>,
) -> E::Float {
    let mut accumulators = [L::splat(E::Float::ZERO); REGISTERS];
    let start = block * E::Float::LANES * 16;
    let limit = row
        .source
        .plan
        .reduced_extent()
        .min(start + E::Float::LANES * 16);
    let mut cursor = start;
    while cursor + E::Float::LANES <= limit {
        for (register, accumulator) in accumulators.iter_mut().enumerate() {
            let value = row.load::<L>(cursor + register * L::WIDTH);
            let mapped = mean.map_or(value, |mean| {
                let delta = value.sub(L::splat(mean));
                delta.mul(delta)
            });
            *accumulator = accumulator.add(mapped);
        }

        cursor += E::Float::LANES;
    }

    let mut lanes = [E::Float::ZERO; LANES];
    for (register, accumulator) in accumulators.into_iter().enumerate() {
        // SAFETY: register widths partition exactly the canonical lane row.
        unsafe { accumulator.store(lanes.as_mut_ptr().add(register * L::WIDTH)) };
    }

    while cursor < limit {
        let slot = (cursor - start) % E::Float::LANES;
        lanes[slot] = lanes[slot] + centered(row.read(cursor), mean);
        cursor += 1;
    }

    fold(&mut lanes[..E::Float::LANES])
}
