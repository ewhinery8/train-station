//! F64 broadcast-reduction adjoint: one canonical tree (`W = 32`, `B = 512`) per destination.
//!
//! The pointwise map of each contribution is applied to the element as it is read, in
//! the IEEE order of the F32 bodies, so no mapped temporary exists. There is no vector
//! row panel here: a mapped F64 reduction walks the source one element at a time.

#![allow(clippy::too_many_arguments)]

use crate::dtype::F64_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelConfiguration, partition_contiguous};
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_for, publish_checked, reduction_force, take_adjoint_panic,
};
use crate::ops::shared::canonical::sum_axes::{AxisPlace, ReduceAxes, coords_mut};
use crate::ops::shared::canonical::sum_map::{SumMap, broadcast_offset};
use crate::ops::shared::canonical::sum_to::{SumToRequest, layout_numel, reduction_schedule_of};
use crate::ops::shared::canonical::{
    BLOCK_F64, BlockSpan, ContiguousLeafF64, LeafKind, block_spans, combine_planned,
    contiguous_block_f64, reduce_blocks, reduce_contiguous_f64, spans_cover, strided_block_f64,
};
use crate::ops::shared::lane_ops::canonical_mul;
use crate::runtime::TeamGrant;
use crate::tensor::Tensor;

/// Sum mapped F64 source contributions onto a checked pooled tensor of `target_shape`.
///
/// # Errors
///
/// [`ErrorKind::Shape`] if the target does not divide the source, [`ErrorKind::Dtype`]
/// unless the source is F64, or an allocation / team failure.
pub(crate) fn sum_to_pooled_f64(request: SumToRequest<'_>) -> Result<Tensor, TensorError> {
    let SumToRequest {
        source,
        source_pointer,
        target_shape,
        leading,
        map,
    } = request;

    let layout = source.layout();
    let destination_count = layout_numel(target_shape);
    let source_count = layout.numel();

    if destination_count == 0 || source_count % destination_count != 0 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "broadcast reduction does not divide the source",
        ));
    }

    let per_destination = source_count / destination_count;
    let runtime = source.value().runtime();
    let mut checked = checkout_for::<f64>(runtime, target_shape, source.value().dtype())?;
    let destination = checked.allocation.as_mut_ptr().cast::<f64>();

    let axes = ReduceAxes::build(layout.shape(), target_shape, leading);
    let packed = axes.packed_suffix(layout) && map.is_identity();
    let kind = LeafKind::from_features(runtime.cpu_features());

    let work = SumWorkF64 {
        source: source_pointer,
        destination,
        layout,
        axes,
        map,
        per_destination,
        destination_count,
        single: per_destination == 1 && leading == 0,
        packed,
        kind,
        panic_after_admit: take_adjoint_panic(),
    };

    let schedule =
        reduction_schedule_of(runtime, &F64_DTYPE, (source_count, per_destination), kind)?;
    crate::ops::shared::adjoint::schedule::bind_and_run(
        ScheduleBind {
            runtime,
            preferred: schedule.preferred,
            candidates: schedule.stored(),
            forced: reduction_force(runtime),
            kernel_name: "sum_to_f64_cpu",
            kernel_version: "1.0.0",
        },
        |grant, bound| run_tree(grant, bound, &work),
    )?;

    Ok(publish_checked(runtime, checked))
}

fn run_tree(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWorkF64<'_>,
) -> Result<(), TensorError> {
    let workers = configuration.workers().max(1) as usize;
    if work.destination_count >= workers && workers > 1 {
        return write_destinations(grant, work, workers);
    }

    let chunk_exp = u32::from(configuration.tile_k());
    let blocks = work.per_destination.div_ceil(BLOCK_F64);
    if workers > 1 && spans_cover(blocks, workers as u32, chunk_exp) {
        let (spans, count) = block_spans(blocks, workers as u32, chunk_exp);
        return write_block_spans(grant, work, (spans, count), blocks);
    }

    let serial = grant.exact_team(grant.client(), 1)?;
    serial.run(|rank| write_serial(work, rank))
}

fn write_destinations(
    grant: &TeamGrant<'_>,
    work: &SumWorkF64<'_>,
    workers: usize,
) -> Result<(), TensorError> {
    grant.run(move |rank| {
        note_worker(work, rank);
        let (start, end) = partition_contiguous(work.destination_count, rank, workers);
        if start >= end {
            return;
        }

        let mut inline = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);
        let blocks = work.per_destination.div_ceil(BLOCK_F64);

        for destination in start..end {
            let sum = total(
                work,
                span_sum(work, (destination, BlockSpan { lo: 0, hi: blocks }), coords),
            );
            // SAFETY: destination partitions are disjoint and the owner joins before publication.
            unsafe { work.destination.add(destination).write(sum) }
        }
    })
}

fn write_serial(work: &SumWorkF64<'_>, rank: usize) {
    note_worker(work, rank);
    if rank != 0 {
        return;
    }

    let mut inline = [0usize; INLINE_RANK];
    let mut heap = Vec::new();
    let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);
    let blocks = work.per_destination.div_ceil(BLOCK_F64);

    for destination in 0..work.destination_count {
        let sum = total(
            work,
            span_sum(work, (destination, BlockSpan { lo: 0, hi: blocks }), coords),
        );
        // SAFETY: rank 0 owns the exclusive output; the owner joins first.
        unsafe { work.destination.add(destination).write(sum) }
    }
}

fn write_block_spans(
    grant: &TeamGrant<'_>,
    work: &SumWorkF64<'_>,
    plan: ([BlockSpan; 4], usize),
    blocks: usize,
) -> Result<(), TensorError> {
    let (spans, count) = plan;

    if count == 0 {
        return Ok(());
    }

    let mut partials = vec![(0usize, 0usize, 0.0f64); work.destination_count * count];
    let slots = PartialSlots(partials.as_mut_ptr());

    grant.run(move |rank| {
        note_worker(work, rank);
        if rank >= count {
            return;
        }

        // Capture the whole Sync slot handle (disjoint field capture would not be Sync).
        let slots = slots;
        let mut inline = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

        for destination in 0..work.destination_count {
            let sum = span_sum(work, (destination, spans[rank]), coords);
            // SAFETY: this rank owns the slot; the owner reads only after the join.
            unsafe {
                slots.0.add(destination * count + rank).write((
                    spans[rank].lo,
                    spans[rank].hi,
                    sum,
                ));
            }
        }
    })?;

    for destination in 0..work.destination_count {
        let start = destination * count;
        let sum = total(
            work,
            combine_planned(blocks, &partials[start..start + count]),
        );
        // SAFETY: workers joined; the caller owns this exclusive output element.
        unsafe { work.destination.add(destination).write(sum) }
    }

    Ok(())
}

/// Canonical sum of the blocks in `place.1` of destination `place.0`.
fn span_sum(work: &SumWorkF64<'_>, place: (usize, BlockSpan), coords: &mut [usize]) -> f64 {
    let (destination, span) = place;

    if work.packed {
        let base = work
            .source
            .wrapping_add(work.layout.byte_offset())
            .cast::<f64>();
        // SAFETY: packed reduced suffix; each destination owns `per_destination` f64s.
        let pointer = unsafe { base.add(destination * work.per_destination) };
        if span.lo == 0 && span.hi == work.per_destination.div_ceil(BLOCK_F64) {
            return reduce_contiguous_f64(pointer, work.per_destination, work.kind);
        }
        return reduce_blocks((span.lo, span.hi), |block| {
            contiguous_block_f64(ContiguousLeafF64 {
                ptr: pointer,
                count: work.per_destination,
                block,
                kind: work.kind,
            })
        });
    }

    mapped_blocks(work, (destination, span), coords)
}

fn mapped_blocks(work: &SumWorkF64<'_>, place: (usize, BlockSpan), coords: &mut [usize]) -> f64 {
    let (destination, span) = place;

    if work.per_destination == 0 {
        return 0.0;
    }

    let rank = coords.len();
    if work.single {
        // A same-shape map adds nothing, so a contribution keeps its sign of zero.
        let offset = work.axes.offset(AxisPlace {
            layout: work.layout,
            dest: destination,
            step: 0,
            coords,
        });
        // SAFETY: offset is a layout-proven initialized f64; leases outlive the join.
        let seed = unsafe { work.source.add(offset).cast::<f64>().read() };
        let value = mapped(work.map, seed, coords, rank);
        return if matches!(work.map, SumMap::Negate) {
            -value
        } else {
            value
        };
    }

    let start = span.lo.saturating_mul(BLOCK_F64);
    let mut offset = work.axes.offset(AxisPlace {
        layout: work.layout,
        dest: destination,
        step: start,
        coords,
    });
    let mut next = start;

    reduce_blocks((span.lo, span.hi), |block| {
        strided_block_f64(work.per_destination, block, |step| {
            if step != next {
                offset = work.axes.offset(AxisPlace {
                    layout: work.layout,
                    dest: destination,
                    step,
                    coords,
                });
                next = step;
            }

            // SAFETY: offset is a layout-proven initialized f64; leases outlive the join.
            let seed = unsafe { work.source.add(offset).cast::<f64>().read() };
            let value = mapped(work.map, seed, coords, rank);
            offset = work.axes.advance_step(work.layout, coords, offset);
            next += 1;
            value
        })
    })
}

/// A destination's value from the canonical sum of its contributions: a negated map sums the
/// seeds and negates the total, as the F32 `NegateBody` does (and for the same reason).
#[inline(always)]
fn total(work: &SumWorkF64<'_>, sum: f64) -> f64 {
    if work.single || !matches!(work.map, SumMap::Negate) {
        return sum;
    }

    if sum == 0.0 { 0.0 } else { -sum }
}

/// The contribution of `seed` at source coordinates `coords`: one IEEE rounding per
/// operation, in the order the F32 mapped bodies use. A negated map contributes the seed;
/// [`total`] and a single contribution negate.
#[inline(always)]
fn mapped(map: SumMap<'_>, seed: f64, coords: &[usize], rank: usize) -> f64 {
    match map {
        SumMap::Identity | SumMap::Negate => seed,
        SumMap::Mul { layout, pointer } => seed * read_broadcast_f64(pointer, layout, coords, rank),
        SumMap::Div { layout, pointer } => seed / read_broadcast_f64(pointer, layout, coords, rank),
        SumMap::DivRight {
            left_layout,
            left,
            right_layout,
            right,
        } => {
            let left = read_broadcast_f64(left, left_layout, coords, rank);
            let right = read_broadcast_f64(right, right_layout, coords, rank);
            // The multiply's canonical NaN, as the F32 `DivRightBody` keeps it.
            canonical_mul(-seed, (left / right) / right)
        }
    }
}

#[inline(always)]
fn read_broadcast_f64(pointer: *const u8, layout: &Layout, coords: &[usize], rank: usize) -> f64 {
    let offset = broadcast_offset(layout, coords, rank);
    // SAFETY: broadcast coordinates are in range for a live factor lease.
    unsafe { pointer.add(offset).cast::<f64>().read() }
}

fn note_worker(work: &SumWorkF64<'_>, rank: usize) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    if work.panic_after_admit && rank == 0 {
        panic!("adjoint worker");
    }
}

#[derive(Clone, Copy)]
struct PartialSlots(*mut (usize, usize, f64));

// SAFETY: the pointer addresses the owner's vector, which outlives the join.
unsafe impl Send for PartialSlots {}
// SAFETY: ranks write disjoint slots and the owner reads only after the join.
unsafe impl Sync for PartialSlots {}

struct SumWorkF64<'a> {
    source: *const u8,
    destination: *mut f64,
    layout: &'a Layout,
    axes: ReduceAxes,
    map: SumMap<'a>,
    per_destination: usize,
    destination_count: usize,
    /// The target has the source's shape: each destination is its one contribution.
    single: bool,
    packed: bool,
    kind: LeafKind,
    panic_after_admit: bool,
}

// SAFETY: the owner joins before dropping any source lease or publishing `destination`.
unsafe impl Send for SumWorkF64<'_> {}
// SAFETY: ranks only read sources and write disjoint partial slots or output destinations.
unsafe impl Sync for SumWorkF64<'_> {}
