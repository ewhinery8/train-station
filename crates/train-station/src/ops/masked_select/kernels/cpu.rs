//! CPU masked_select kernels: ordered compaction by block.
//!
//! Each block owns `counts[block]` output slots. AVX2 shuffles complete groups
//! into selection order and stores only their selected lanes. The scalar path
//! advances its output slot only for nonzero mask bytes. Both paths stop at the
//! block quota and count the remainder to reject a mask changed after discovery.

use crate::dtype::BOOL_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelOutcome, KernelSignature, LiveSpan, cap_workers, elementwise_candidates,
    partition_contiguous, signature_access,
};
use crate::ops::copy::host_width;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::broadcast::infer_broadcast;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::index_lines::{
    Channels, FirstFailure, Run, Segments, copy_configurations, nonempty_shape, nonempty_strides,
};
use crate::ops::shared::simd::{CpuFeatures, Isa};
use crate::ops::shared::small::Small;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

use crate::ops::masked_select::Discovery;
use crate::ops::masked_select::MASKED_SELECT;
use crate::ops::masked_select::blocks::{BLOCK, block_count, block_span, count_nonzero};

/// Compacts the selected elements of the broadcast source into a fresh vector.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedSelectCpuKernel;

/// AVX2 shuffle compaction of contiguous inner runs, with exact quota stores.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedSelectCpuAvx2Kernel;

/// Operand bases of a compaction. Ranks share them and write disjoint output.
#[derive(Clone, Copy)]
pub(crate) struct Operands {
    pub(crate) mask: *const u8,
    pub(crate) source: *const u8,
    pub(crate) output: *mut u8,
    pub(crate) width: usize,
}

// SAFETY: the launch joins before the operands drop; ranks read the mask and
// source and write the disjoint output slots their blocks own.
unsafe impl Send for Operands {}
// SAFETY: as above.
unsafe impl Sync for Operands {}

/// The common-shape walk of one call: shape and the mask and source strides.
pub(crate) struct Geometry<'a> {
    pub(crate) shape: &'a [usize],
    pub(crate) strides: [&'a [isize]; 2],
    pub(crate) bases: [isize; 2],
    pub(crate) positions: usize,
    pub(crate) counts: &'a [u32],
}

// SAFETY: `supports` admits a host-width source and a Bool mask on cpu whose
// shapes broadcast, a resolved count and block table that agree with the
// position count and the output length, and a packed vector output from offset
// 0. `run` writes output slot `base + c` only while `c` is below the block's
// quota, and the quotas sum to the output length, so every write is inside the
// output and every slot is written by exactly one block. A block that does not
// fill its quota is reported, never published.
unsafe impl Kernel for MaskedSelectCpuKernel {
    type Attributes = Discovery;

    fn supports(&self, discovery: &Discovery, signature: KernelSignature<'_>) -> bool {
        let Discovery::Resolved { count, blocks } = discovery else {
            return false;
        };
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let ([source, mask], [output]) = (inputs, outputs) else {
            return false;
        };
        let Ok(common) = infer_broadcast(source.shape(), mask.shape(), 1) else {
            return false;
        };
        host_width(source.dtype).is_some()
            && output.dtype == source.dtype
            && mask.dtype == BOOL_DTYPE.identity()
            && [source.device, mask.device, output.device]
                .iter()
                .all(|device| *device == CPU_DEVICE)
            && source.layout.element_stride() == output.layout.element_stride()
            && mask.layout.element_stride() == BOOL_DTYPE.element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.shape() == [*count]
            && blocks.as_slice().len() == block_count(common.numel())
            && blocks.total() == *count
    }

    fn configurations(
        &self,
        _discovery: &Discovery,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let signature = query.signature();
        let positions =
            infer_broadcast(signature.inputs[0].shape(), signature.inputs[1].shape(), 1)
                .map_or(1, |common| common.numel());
        copy_configurations(query, block_count(positions))
    }

    fn run(
        &self,
        discovery: &Discovery,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_select::<false>(discovery, call)
    }
}

// SAFETY: the scalar kernel's layout/quota contract applies; the specialist
// additionally requires AVX2 and unit-stride inner runs.
unsafe impl Kernel for MaskedSelectCpuAvx2Kernel {
    type Attributes = Discovery;

    fn supports(&self, discovery: &Discovery, signature: KernelSignature<'_>) -> bool {
        Isa::Avx2.host_available()
            && MaskedSelectCpuKernel.supports(discovery, signature)
            && signature.inputs[0].layout.byte_strides().last().copied()
                == Some(signature.inputs[0].layout.element_stride() as isize)
            && signature.inputs[1].layout.byte_strides().last().copied() == Some(1)
            && signature.inputs[0].shape().last() == signature.inputs[1].shape().last()
    }

    fn configurations(&self, _: &Discovery, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let positions = infer_broadcast(
            query.signature().inputs[0].shape(),
            query.signature().inputs[1].shape(),
            1,
        )
        .expect("supports checked broadcast")
        .numel();
        mask_configurations(query, block_count(positions), IsaLane::Avx2)
    }

    fn run(
        &self,
        discovery: &Discovery,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_select::<true>(discovery, call)
    }
}

/// SIMD data-movement schedules, bounded by independently writable work units.
pub(in crate::ops) fn mask_configurations(
    query: ConfigurationQuery<'_>,
    work_units: usize,
    isa: IsaLane,
) -> ConfigurationSet {
    let (logical_bytes, cache_bytes, issued_bytes) = signature_access(query.signature());
    let output = query.signature().outputs[0].layout;

    elementwise_candidates(ElementwiseSpec {
        isa,
        span: LiveSpan::Packed,
        numel: output.numel(),
        worker_limit: cap_workers(query).min(work_units.clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 0,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: output.element_stride() as u16,
        proposal: query.proposal(),
    })
    .scalar_cleanup_only()
}

fn run_select<const VECTOR: bool>(
    discovery: &Discovery,
    mut call: KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let Discovery::Resolved { blocks, .. } = discovery else {
        unreachable!("supports admits resolved attributes only")
    };
    if call.outputs()[0].spec().layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let [source, mask] = [call.inputs()[0], call.inputs()[1]];
    let common = infer_broadcast(source.spec().layout.shape(), mask.spec().layout.shape(), 1)?;
    let mut mask_strides = Small::<isize, INLINE_RANK>::filled(common.rank(), 0);
    let mut source_strides = Small::<isize, INLINE_RANK>::filled(common.rank(), 0);
    fill_input_strides(
        mask.spec().layout,
        common.shape(),
        mask_strides.as_mut_slice(),
    );
    fill_input_strides(
        source.spec().layout,
        common.shape(),
        source_strides.as_mut_slice(),
    );

    let geometry = Geometry {
        shape: nonempty_shape(common.shape()),
        strides: [
            nonempty_strides(mask_strides.as_slice()),
            nonempty_strides(source_strides.as_slice()),
        ],
        bases: [
            mask.spec().layout.byte_offset() as isize,
            source.spec().layout.byte_offset() as isize,
        ],
        positions: common.numel(),
        counts: blocks.as_slice(),
    };

    let operands = Operands {
        mask: mask.as_ptr(),
        source: source.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        width: source.spec().layout.element_stride(),
    };

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);
    let first = FirstFailure::new();

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let range = partition_contiguous(geometry.counts.len(), rank, workers);
        if range.0 < range.1 {
            // SAFETY: `supports` fixed the geometry and the quotas; the
            // dispatcher realized both inputs and owns the output until the join.
            unsafe { compact_blocks_with::<VECTOR>(&geometry, (operands, range, &first)) };
        }
    })?;

    match first.get() {
        Some(_) => Err(TensorError::new(
            ErrorKind::Execution,
            "masked_select mask changed after its count was taken",
        )),
        None => Ok(KernelOutcome::Ready),
    }
}

/// Compacts blocks `range` and records a block whose mask no longer matches its count.
///
/// # Safety
///
/// `range` lies inside `counts`, whose sum fits the output behind
/// `operands.output`. The mask and source strides address initialized elements
/// for every position of `geometry`. The output is exclusively owned.
pub(crate) unsafe fn compact_blocks(
    geometry: &Geometry<'_>,
    work: (Operands, (usize, usize), &FirstFailure),
) {
    // SAFETY: forwarded from the caller.
    unsafe { compact_blocks_with::<false>(geometry, work) };
}

/// Compacts with the AVX2 shuffle tables when the owning runtime permits them.
///
/// Unit-stride runs use the same body as `masked_select_cpu_avx2`. Every other
/// run keeps the scalar walk, including a stale quota.
///
/// # Safety
///
/// As [`compact_blocks`]. `features` is the owning runtime's host-intersected mask.
pub(crate) unsafe fn compact_blocks_with_features(
    geometry: &Geometry<'_>,
    work: (Operands, (usize, usize), &FirstFailure),
    features: CpuFeatures,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if features.avx2() {
        // SAFETY: forwarded from the caller; the runtime permits AVX2, without FMA.
        unsafe { return compact_blocks_with::<true>(geometry, work) };
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = features;
    // SAFETY: forwarded from the caller. Restricted runtimes keep the scalar walk.
    unsafe { compact_blocks(geometry, work) };
}

/// # Safety
/// As [`compact_blocks`]; `VECTOR` additionally requires AVX2 on x86.
pub(in crate::ops::masked_select) unsafe fn compact_blocks_with<const VECTOR: bool>(
    geometry: &Geometry<'_>,
    work: (Operands, (usize, usize), &FirstFailure),
) {
    let (operands, (first_block, end_block), first) = work;
    let counts = geometry.counts;

    let mut walk = Segments::<2>::at(
        Channels {
            shape: geometry.shape,
            strides: geometry.strides,
            bases: geometry.bases,
        },
        first_block * BLOCK,
    );
    let steps = walk.steps();
    let mut base: usize = counts[..first_block]
        .iter()
        .map(|&count| count as usize)
        .sum();

    for (block, &quota) in counts.iter().enumerate().take(end_block).skip(first_block) {
        let quota = quota as usize;
        let mut left = block_span(block, geometry.positions).1;
        let mut filled = 0usize;
        let mut stale = false;

        while left > 0 {
            let run = walk.next(left);
            left -= run.len;
            // SAFETY: forwarded from the caller; `filled < quota` bounds the writes.
            let (used, now) =
                unsafe { compact_run::<VECTOR>((operands, base), (&run, steps), (filled, quota)) };
            filled = now;

            if used < run.len {
                // The quota filled inside this run: the rest of it must hold no selection.
                // SAFETY: forwarded from the caller.
                stale |= unsafe {
                    count_nonzero(
                        operands
                            .mask
                            .offset(run.offsets[0] + used as isize * steps[0]),
                        steps[0],
                        run.len - used,
                    )
                } != 0;
            }
        }

        if stale || filled != quota {
            first.note(block);
            return;
        }
        base += quota;
    }
}

/// Stores elements from the start of `run` until the quota is full; returns the
/// elements consumed and the slots filled.
///
/// # Safety
///
/// As [`compact_blocks`] for the elements of `run`; slot `base + filled` is
/// below `base + quota`, which is inside the output. `VECTOR` requires AVX2.
#[inline]
unsafe fn compact_run<const VECTOR: bool>(
    slots: (Operands, usize),
    run: (&Run<2>, [isize; 2]),
    fill: (usize, usize),
) -> (usize, usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (used, filled) = if VECTOR && run.1 == [1, slots.0.width as isize] {
        // SAFETY: the specialist requires AVX2; this run is contiguous.
        unsafe { super::simd::compact(slots, run.0, fill) }
    } else {
        (0, fill.0)
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (used, filled) = (0, fill.0);

    let tail = Run {
        offsets: [
            run.0.offsets[0] + used as isize * run.1[0],
            run.0.offsets[1] + used as isize * run.1[1],
        ],
        len: run.0.len - used,
    };
    let run = (&tail, run.1);
    let fill = (filled, fill.1);

    // SAFETY: forwarded from the caller for the matching element type.
    let (tail_used, filled) = unsafe {
        match slots.0.width {
            1 => compact_typed::<u8>(slots, run, fill),
            2 => compact_typed::<u16>(slots, run, fill),
            4 => compact_typed::<u32>(slots, run, fill),
            8 => compact_typed::<u64>(slots, run, fill),
            16 => compact_typed::<u128>(slots, run, fill),
            _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
        }
    };

    (used + tail_used, filled)
}

/// # Safety
/// As [`compact_run`] for `size_of::<T>() == width`.
#[inline(always)]
unsafe fn compact_typed<T: Copy>(
    slots: (Operands, usize),
    run: (&Run<2>, [isize; 2]),
    fill: (usize, usize),
) -> (usize, usize) {
    let (operands, base) = slots;
    let (run, [mask_step, source_step]) = run;
    let (mut filled, quota) = fill;
    let [mut mask_at, mut source_at] = run.offsets;
    let output = operands.output.cast::<T>().wrapping_add(base);
    let mut used = 0usize;

    while filled < quota && used < run.len {
        // SAFETY: forwarded from the caller; `filled < quota` keeps the slot in the output.
        unsafe {
            output.add(filled).write(
                operands
                    .source
                    .offset(source_at)
                    .cast::<T>()
                    .read_unaligned(),
            );
            filled += usize::from(operands.mask.offset(mask_at).read() != 0);
        }

        mask_at += mask_step;
        source_at += source_step;
        used += 1;
    }

    (used, filled)
}

pub(in crate::ops::masked_select) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        MASKED_SELECT,
        ("masked_select_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        MaskedSelectCpuKernel,
    )?;
    register_cpu_kernel(
        builder,
        MASKED_SELECT,
        ("masked_select_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        MaskedSelectCpuAvx2Kernel,
    )
}
