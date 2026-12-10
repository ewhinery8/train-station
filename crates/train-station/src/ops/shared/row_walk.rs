//! Canonical sums over reduction rows. Does not allocate a host vector of values.

#![allow(clippy::too_many_arguments)]

use crate::error::TensorError;
use crate::kernel::{KernelCall, partition_contiguous};
use crate::layout::Layout;
#[cfg(test)]
use crate::ops::shared::canonical::strided_block;
use crate::ops::shared::canonical::{BLOCK, LANES, LeafMap, fold_lanes, reduce_blocks};
use crate::ops::shared::lanes::Lanes;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16};
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::simd::Isa;

/// Borrowed input row. The launch joins before the leases drop.
#[derive(Clone, Copy)]
pub(crate) struct RowSource<'a> {
    pub ptr: *const u8,
    pub layout: &'a Layout,
    pub plan: &'a Reduction,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl Send for RowSource<'_> {}
// SAFETY: workers only read the input.
unsafe impl Sync for RowSource<'_> {}

#[inline]
pub(crate) fn read_step(source: &RowSource<'_>, row: usize, step: usize) -> f32 {
    let offset = source.plan.element_offset(source.layout, (row, step));
    // SAFETY: `element_offset` is a logical f32 slot of this input.
    unsafe { source.ptr.add(offset).cast::<f32>().read() }
}

/// Canonical tree of `map(x)` over one output row.
#[cfg(test)]
pub(crate) fn canonical_sum(source: &RowSource<'_>, row: usize, map: impl Fn(f32) -> f32) -> f32 {
    let extent = source.plan.reduced_extent();

    if extent == 0 {
        return 0.0;
    }

    let blocks = extent.div_ceil(BLOCK);
    reduce_blocks((0, blocks), |block| {
        strided_block(extent, block, |step| map(read_step(source, row, step)))
    })
}

/// One logical row with its packed address and host-safe leaf ISA resolved once.
pub(crate) struct RowLeaf<'a> {
    source: RowSource<'a>,
    row: usize,
    packed: Option<*const f32>,
    isa: Option<Isa>,
}

impl<'a> RowLeaf<'a> {
    pub(crate) fn new(source: RowSource<'a>, row: usize, isa: Option<Isa>) -> Self {
        let packed = (source.plan.reduced_extent() != 0
            && source.plan.packed_suffix(source.layout))
        .then(|| {
            let offset = source.plan.element_offset(source.layout, (row, 0));
            // SAFETY: this nonempty row belongs to the live input.
            unsafe { source.ptr.add(offset).cast::<f32>() }
        });
        Self {
            source,
            row,
            packed,
            isa: isa.filter(|isa| isa.host_available()),
        }
    }

    pub(crate) fn sum<M: LeafMap>(&self, map: M) -> f32 {
        let blocks = self.source.plan.reduced_extent().div_ceil(BLOCK);
        reduce_blocks((0, blocks), |block| self.block::<M, false>(block, map))
    }

    /// `PRODUCT` changes only the identity and combining operation, never the lane tree.
    pub(crate) fn block<M: LeafMap, const PRODUCT: bool>(&self, block: usize, map: M) -> f32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        match self.isa {
            // SAFETY: construction intersected the requested ISA with host support.
            Some(Isa::Sse) => return unsafe { row_sse::<M, PRODUCT>(self, block, map) },
            // SAFETY: construction intersected the requested ISA with host support.
            Some(Isa::Avx2) => return unsafe { row_avx2::<M, PRODUCT>(self, block, map) },
            // SAFETY: construction intersected the requested ISA with host support.
            Some(Isa::Avx512) => return unsafe { row_avx512::<M, PRODUCT>(self, block, map) },
            None => {}
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = self.isa;

        let mut lanes = [if PRODUCT { 1.0 } else { 0.0 }; LANES];
        let start = block * BLOCK;
        let limit = self.source.plan.reduced_extent().min(start + BLOCK);
        for step in start..limit {
            let value = map.scalar(self.read(step));
            let slot = &mut lanes[(step - start) % LANES];
            *slot = combine::<PRODUCT>(*slot, value);
        }

        fold_row::<PRODUCT>(&mut lanes)
    }

    #[inline(always)]
    fn read(&self, step: usize) -> f32 {
        if let Some(pointer) = self.packed {
            // SAFETY: the caller reads an initialized element within this packed row.
            return unsafe { pointer.add(step).read() };
        }
        read_step(&self.source, self.row, step)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn load<L: Lanes>(&self, step: usize) -> L {
        if let Some(pointer) = self.packed {
            // SAFETY: the caller only loads complete vectors within this packed row.
            return unsafe { L::load(pointer.add(step)) };
        }

        let mut values = [0.0f32; 16];
        for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            *value = read_step(&self.source, self.row, step + lane);
        }

        // SAFETY: every lane in the local gather buffer is initialized.
        unsafe { L::load(values.as_ptr()) }
    }
}

#[inline(always)]
fn combine<const PRODUCT: bool>(left: f32, right: f32) -> f32 {
    if PRODUCT { left * right } else { left + right }
}

#[inline]
fn fold_row<const PRODUCT: bool>(lanes: &mut [f32; LANES]) -> f32 {
    if !PRODUCT {
        return fold_lanes(lanes);
    }

    let mut width = LANES / 2;
    while width >= 1 {
        for index in 0..width {
            lanes[index] *= lanes[index + width];
        }
        width /= 2;
    }

    lanes[0]
}

/// # Safety
/// The host supports SSE2; the row source remains live throughout the call.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn row_sse<M: LeafMap, const PRODUCT: bool>(row: &RowLeaf<'_>, block: usize, map: M) -> f32 {
    row_lanes::<M, F32x4, PRODUCT, 16>(row, block, map)
}

/// # Safety
/// The host supports AVX2; the row source remains live throughout the call.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn row_avx2<M: LeafMap, const PRODUCT: bool>(
    row: &RowLeaf<'_>,
    block: usize,
    map: M,
) -> f32 {
    row_lanes::<M, F32x8, PRODUCT, 8>(row, block, map)
}

/// # Safety
/// The host supports AVX-512F; the row source remains live throughout the call.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn row_avx512<M: LeafMap, const PRODUCT: bool>(
    row: &RowLeaf<'_>,
    block: usize,
    map: M,
) -> f32 {
    row_lanes::<M, F32x16, PRODUCT, 4>(row, block, map)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn row_lanes<M: LeafMap, L: Lanes, const PRODUCT: bool, const REGISTERS: usize>(
    row: &RowLeaf<'_>,
    block: usize,
    map: M,
) -> f32 {
    let identity = if PRODUCT { 1.0 } else { 0.0 };
    let mut accumulators = [L::splat(identity); REGISTERS];

    let start = block * BLOCK;
    let limit = row.source.plan.reduced_extent().min(start + BLOCK);
    let mut cursor = start;

    while cursor + LANES <= limit {
        for (register, accumulator) in accumulators.iter_mut().enumerate() {
            let values = map.pack(row.load::<L>(cursor + register * L::WIDTH));
            *accumulator = if PRODUCT {
                accumulator.mul(values)
            } else {
                accumulator.add(values)
            };
        }
        cursor += LANES;
    }

    let mut lanes = [identity; LANES];
    for (register, accumulator) in accumulators.into_iter().enumerate() {
        // SAFETY: the register widths partition exactly the 64 canonical lanes.
        unsafe { accumulator.store(lanes.as_mut_ptr().add(register * L::WIDTH)) };
    }

    while cursor < limit {
        let value = map.scalar(row.read(cursor));
        let slot = &mut lanes[(cursor - start) % LANES];
        *slot = combine::<PRODUCT>(*slot, value);
        cursor += 1;
    }

    fold_row::<PRODUCT>(&mut lanes)
}

/// Exclusive output pointer. Ranks write disjoint slots.
#[derive(Clone, Copy)]
pub(crate) struct SyncOut(*mut u8);

// SAFETY: the pointer addresses the output lease, which outlives the join.
unsafe impl Send for SyncOut {}
// SAFETY: ranks write disjoint output elements.
unsafe impl Sync for SyncOut {}

impl SyncOut {
    #[inline]
    pub(crate) const fn new(ptr: *mut u8) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) fn store(self, base: usize, index: usize, value: f32) {
        store_contiguous(self.0, base, index, value);
    }
}

#[inline]
pub(crate) fn store_contiguous(ptr: *mut u8, base: usize, index: usize, value: f32) {
    let offset = base.wrapping_add(index.wrapping_mul(4));
    // SAFETY: `index` is an exclusive f32 slot of the output lease.
    unsafe { ptr.add(offset).cast::<f32>().write(value) }
}

pub(crate) fn for_output_rows(
    call: &KernelCall<'_>,
    count: usize,
    body: impl Fn(usize) + Sync,
) -> Result<(), TensorError> {
    if count == 0 {
        return Ok(());
    }

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers().max(1) as usize)
        .unwrap_or(1);

    call.run_ranked(workers, move |rank| {
        if rank >= workers {
            return;
        }
        let (start, end) = partition_contiguous(count, rank, workers);
        for row in start..end {
            body(row);
        }
    })
}

/// Contiguous logical index of reduced step `step` in output row `row`.
pub(crate) fn logical_index(
    shape: &[usize],
    reduced: &[usize],
    kept: &[usize],
    row: usize,
    step: usize,
) -> usize {
    let mut linear = 0usize;

    for axis in 0..shape.len() {
        let coord = if reduced.contains(&axis) {
            digit(step, reduced, shape, axis)
        } else {
            digit(row, kept, shape, axis)
        };
        linear = linear.wrapping_mul(shape[axis]).wrapping_add(coord);
    }

    linear
}

fn digit(index: usize, axes: &[usize], shape: &[usize], axis: usize) -> usize {
    let mut later = 1usize;
    for &item in axes.iter().rev() {
        if item == axis {
            let dim = shape[axis].max(1);
            return (index / later) % dim;
        }
        later = later.saturating_mul(shape[item].max(1));
    }
    0
}

/// Implements `Kernel` for four already-declared reduction kernel structs, one per ISA lane.
///
/// `$supports` / `$configs` / `$run` are function paths. `$run` is called as
/// `run(attributes, &mut call)`; the `with_isa` form calls
/// `run(attributes, &mut call, isa)` with the lane's `Option<Isa>` (`None` is scalar).
/// `supports_first` (used by `reduction_isa_kernels!`) evaluates `$supports` before the
/// host gate; the default evaluates the gate first.
macro_rules! impl_reduction_kernels {
    (@supports gate_first, $supports:path, $attributes:ident, $signature:ident, $isa:expr) => {
        match $isa {
            Some(isa) => isa.host_available() && $supports($attributes, $signature),
            None => $supports($attributes, $signature),
        }
    };
    (@supports supports_first, $supports:path, $attributes:ident, $signature:ident, $isa:expr) => {{
        let ok = $supports($attributes, $signature);
        match $isa {
            Some(isa) => isa.host_available() && ok,
            None => ok,
        }
    }};
    (@run plain, $run:path, $attributes:ident, $call:ident, $isa:expr) => {
        $run($attributes, &mut $call)
    };
    (@run with_isa, $run:path, $attributes:ident, $call:ident, $isa:expr) => {
        $run($attributes, &mut $call, $isa)
    };
    (@lanes $form:ident, $order:ident, $attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        macro_rules! __reduce_one {
            ($ty:ty, $isa:expr) => {
                // SAFETY: `supports` gates the dtype, device and layout contract of this
                // operation and `run` fully writes the output it was granted; each
                // operation's `supports` states its own contract.
                unsafe impl $crate::kernel::Kernel for $ty {
                    type Attributes = $attr;
                    fn supports(
                        &self,
                        attributes: &$attr,
                        signature: $crate::kernel::KernelSignature<'_>,
                    ) -> bool {
                        $crate::ops::shared::row_walk::impl_reduction_kernels!(@supports $order, $supports, attributes, signature, $isa)
                    }

                    fn configurations(
                        &self,
                        attributes: &$attr,
                        query: $crate::kernel::ConfigurationQuery<'_>,
                    ) -> $crate::kernel::ConfigurationSet {
                        let lane = $crate::ops::shared::drivers::run::isa_lane($isa);
                        $configs(attributes, query, lane)
                    }

                    fn run(
                        &self,
                        attributes: &$attr,
                        mut call: $crate::kernel::KernelCall<'_>,
                    ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                        $crate::ops::shared::row_walk::impl_reduction_kernels!(@run $form, $run, attributes, call, $isa)
                    }
                }
            };
        }
        __reduce_one!($scalar, Option::<$crate::ops::shared::simd::Isa>::None);
        __reduce_one!($sse, Some($crate::ops::shared::simd::Isa::Sse));
        __reduce_one!($avx2, Some($crate::ops::shared::simd::Isa::Avx2));
        __reduce_one!($avx512, Some($crate::ops::shared::simd::Isa::Avx512));
    };
    (supports_first $attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        $crate::ops::shared::row_walk::impl_reduction_kernels!(@lanes plain, supports_first, $attr, $supports, $configs, $run, $scalar, $sse, $avx2, $avx512);
    };
    (with_isa $attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        $crate::ops::shared::row_walk::impl_reduction_kernels!(@lanes with_isa, gate_first, $attr, $supports, $configs, $run, $scalar, $sse, $avx2, $avx512);
    };
    ($attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        $crate::ops::shared::row_walk::impl_reduction_kernels!(@lanes plain, gate_first, $attr, $supports, $configs, $run, $scalar, $sse, $avx2, $avx512);
    };
}

pub(crate) use impl_reduction_kernels;

/// Four reduction kernels. `$supports` / `$configs` / `$run` are function paths.
macro_rules! reduction_isa_kernels {
    (with_isa $attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        $crate::ops::shared::row_walk::reduction_isa_kernels!(@declare with_isa, $attr, $supports, $configs, $run, $scalar, $sse, $avx2, $avx512);
    };
    ($attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        $crate::ops::shared::row_walk::reduction_isa_kernels!(@declare plain, $attr, $supports, $configs, $run, $scalar, $sse, $avx2, $avx512);
    };
    (@declare $form:ident, $attr:ty, $supports:path, $configs:path, $run:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        #[doc = concat!("`", stringify!($scalar), "`: the portable scalar CPU lane of the F32 reduction kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $scalar;
        #[doc = concat!("`", stringify!($sse), "`: the SSE CPU lane of the F32 reduction kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $sse;
        #[doc = concat!("`", stringify!($avx2), "`: the AVX2 CPU lane of the F32 reduction kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx2;
        #[doc = concat!("`", stringify!($avx512), "`: the AVX-512 CPU lane of the F32 reduction kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx512;
        $crate::ops::shared::row_walk::impl_reduction_kernels!(
            @lanes $form, supports_first, $attr, $supports, $configs, $run, $scalar, $sse, $avx2, $avx512
        );
    };
}

pub(crate) use reduction_isa_kernels;
