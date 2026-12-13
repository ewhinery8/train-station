//! Broadcast-reduction adjoint. One canonical tree per destination, written in place.

#![allow(clippy::too_many_arguments)]

use crate::dtype::{Dtype, F32_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, IsaLane, KernelConfiguration, KernelSignature, partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_f32, prefer_schedule, publish_checked, reduction_force,
    take_adjoint_panic,
};
use crate::ops::shared::canonical::{
    BLOCK, BlockSpan, ContiguousLeaf, LeafKind, block_spans, combine_planned, contiguous_block,
    reduce_blocks, reduce_contiguous, spans_cover, strided_block,
};
use crate::runtime::{CPU_DEVICE, TeamGrant};
use crate::tensor::Tensor;

pub(crate) use crate::ops::shared::canonical::sum_map::SumMap;
pub(crate) use crate::ops::shared::canonical::sum_to_f64::sum_to_pooled_f64;
pub(crate) use crate::ops::shared::canonical::sum_to_half::sum_to_half;

use crate::ops::shared::canonical;
use crate::ops::shared::canonical::sum_axes::{AxisPlace, ReduceAxes, coords_mut};
use crate::ops::shared::canonical::sum_body::IdentityBody;
use crate::ops::shared::rank_slots::Slots;

/// Borrowed broadcast reduction. Every pointed-to lease outlives this request.
pub(crate) struct SumToRequest<'a> {
    pub source: &'a Tensor,
    pub source_pointer: *const u8,
    pub target_shape: &'a [usize],
    pub leading: usize,
    pub map: SumMap<'a>,
}

/// Sum mapped source contributions onto a checked pooled tensor of `target_shape`.
pub(crate) fn sum_to_pooled(request: SumToRequest<'_>) -> Result<Tensor, TensorError> {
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
    let mut checked = checkout_f32(runtime, target_shape, source.value().dtype())?;
    let destination = checked.allocation.as_mut_ptr().cast::<f32>();

    let axes = ReduceAxes::build(layout.shape(), target_shape, leading);
    let packed = axes.packed_suffix(layout) && map.is_identity();
    let kind = LeafKind::from_features(runtime.cpu_features());
    let seed_repeat = axes.repeated_seed(layout);
    let uniform = seed_repeat && axes.uniform_seed(layout);
    let dest_stride = axes.destination_stride(layout);

    let work = SumWork {
        source: source_pointer,
        destination,
        layout,
        axes,
        map,
        per_destination,
        destination_count,
        single: per_destination == 1 && leading == 0,
        packed,
        seed_repeat,
        uniform,
        dest_stride,
        kind,
        panic_after_admit: take_adjoint_panic(),
    };

    let schedule = reduction_schedule(runtime, source_count, per_destination, kind)?;
    crate::ops::shared::adjoint::schedule::bind_and_run(
        ScheduleBind {
            runtime,
            preferred: schedule.preferred,
            candidates: schedule.stored(),
            forced: reduction_force(runtime),
            kernel_name: "sum_to_cpu",
            kernel_version: "1.0.0",
        },
        |grant, bound| {
            if work.map.is_identity() {
                run_tree(grant, bound, &work)
            } else {
                canonical::sum_fast::dispatch(grant, bound, &work)
            }
        },
    )?;

    Ok(publish_checked(runtime, checked))
}

pub(in crate::ops::shared) struct ReductionSchedule {
    pub(in crate::ops::shared) preferred: KernelConfiguration,
    candidates: [KernelConfiguration; 8],
    length: usize,
}

fn reduction_schedule(
    runtime: &crate::runtime::Runtime,
    source_count: usize,
    per_destination: usize,
    kind: LeafKind,
) -> Result<ReductionSchedule, TensorError> {
    reduction_schedule_of(runtime, &F32_DTYPE, (source_count, per_destination), kind)
}

/// Candidate teams for one reduction of `source_count` elements of `dtype`.
pub(in crate::ops::shared) fn reduction_schedule_of(
    runtime: &crate::runtime::Runtime,
    dtype: &Dtype,
    counts: (usize, usize),
    kind: LeafKind,
) -> Result<ReductionSchedule, TensorError> {
    let (source_count, per_destination) = counts;
    let probe = Layout::from_shape(&[source_count], dtype.element_stride())?;

    let spec = TensorSpec {
        dtype: dtype.identity(),
        layout: &probe,
        device: CPU_DEVICE,
    };

    let hardware = runtime.cpu_hardware();
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: std::slice::from_ref(&spec),
            outputs: &[],
            numerics: runtime.numerics(),
        },
        Some(&hardware),
        worker_limit,
    );

    let set = crate::kernel::reduction_tree_chunks(query, isa_lane(kind), per_destination);
    let slice = set.as_slice();
    let mut candidates = [KernelConfiguration::OPAQUE; 8];
    candidates[..slice.len()].copy_from_slice(slice);
    let preferred = prefer_schedule(slice);

    Ok(ReductionSchedule {
        preferred,
        candidates,
        length: slice.len(),
    })
}

impl ReductionSchedule {
    pub(in crate::ops::shared) fn stored(&self) -> &[KernelConfiguration] {
        &self.candidates[..self.length]
    }
}

fn run_tree(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
) -> Result<(), TensorError> {
    if work.uniform && work.map.is_identity() {
        let sum =
            crate::ops::shared::canonical::repeated_sum(uniform_seed(work), work.per_destination);
        return fill_value(grant, configuration, work, sum);
    }

    // A leading reduction (a bias gradient) reads rows of adjacent destinations: lanes run
    // across them, with the walk's tree per destination and no coordinate step per element.
    if !work.single && !work.packed && canonical::sum_fast::row_walk(work) {
        let walk = canonical::sum_fast::run::<IdentityBody, { canonical::sum_fast::WALK_ROW }>;
        return walk(grant, configuration, work, IdentityBody);
    }

    let workers = configuration.workers().max(1) as usize;
    if work.destination_count >= workers && workers > 1 {
        return write_destinations(grant, work, workers);
    }

    let chunk_exp = u32::from(configuration.tile_k());
    let blocks = work.per_destination.div_ceil(BLOCK);
    if workers > 1 && spans_cover(blocks, workers as u32, chunk_exp) {
        let (spans, count) = block_spans(blocks, workers as u32, chunk_exp);
        return write_block_spans(grant, work, spans, count, blocks);
    }

    let serial = grant.exact_team(grant.client(), 1)?;
    serial.run(|rank| write_serial(work, rank))
}

fn write_destinations(
    grant: &TeamGrant<'_>,
    work: &SumWork<'_>,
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

        for destination in start..end {
            let sum = full_sum(work, destination, coords);
            // SAFETY: destination partitions are disjoint and the owner joins before publication.
            unsafe { work.destination.add(destination).write(sum) }
        }
    })
}

fn write_serial(work: &SumWork<'_>, rank: usize) {
    note_worker(work, rank);
    if rank != 0 {
        return;
    }

    let mut inline = [0usize; INLINE_RANK];
    let mut heap = Vec::new();
    let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

    for destination in 0..work.destination_count {
        let sum = full_sum(work, destination, coords);
        // SAFETY: rank 0 owns the exclusive output; the owner joins first.
        unsafe { work.destination.add(destination).write(sum) }
    }
}

fn full_sum(work: &SumWork<'_>, destination: usize, coords: &mut [usize]) -> f32 {
    if work.packed {
        let base = work
            .source
            .wrapping_add(work.layout.byte_offset())
            .cast::<f32>();
        // SAFETY: packed reduced suffix; each destination owns `per_destination` f32s.
        let pointer = unsafe { base.add(destination * work.per_destination) };
        return reduce_contiguous(pointer, work.per_destination, work.kind);
    }

    let blocks = work.per_destination.div_ceil(BLOCK);
    mapped_blocks(work, destination, BlockSpan { lo: 0, hi: blocks }, coords)
}

fn write_block_spans(
    grant: &TeamGrant<'_>,
    work: &SumWork<'_>,
    spans: [BlockSpan; 4],
    count: usize,
    blocks: usize,
) -> Result<(), TensorError> {
    if count == 0 {
        return Ok(());
    }

    let mut partials = vec![(0usize, 0usize, 0.0f32); work.destination_count * count];
    let slots = Slots::new(partials.as_mut_ptr());

    grant.run(move |rank| {
        note_worker(work, rank);
        if rank >= count {
            return;
        }

        let mut inline = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

        for destination in 0..work.destination_count {
            let sum = span_sum(SpanPlace {
                work,
                destination,
                span: spans[rank],
                coords,
            });
            slots.write(
                destination * count + rank,
                (spans[rank].lo, spans[rank].hi, sum),
            );
        }
    })?;

    for destination in 0..work.destination_count {
        let start = destination * count;
        let total = combine_planned(blocks, &partials[start..start + count]);
        // SAFETY: workers joined; the caller owns this exclusive output element.
        unsafe { work.destination.add(destination).write(total) }
    }

    Ok(())
}

struct SpanPlace<'a> {
    work: &'a SumWork<'a>,
    destination: usize,
    span: BlockSpan,
    coords: &'a mut [usize],
}

fn span_sum(place: SpanPlace<'_>) -> f32 {
    let SpanPlace {
        work,
        destination,
        span,
        coords,
    } = place;

    if work.packed {
        let base = work
            .source
            .wrapping_add(work.layout.byte_offset())
            .cast::<f32>();
        // SAFETY: packed reduced suffix; each destination owns `per_destination` f32s.
        let pointer = unsafe { base.add(destination * work.per_destination) };
        return reduce_blocks((span.lo, span.hi), |block| {
            contiguous_block(ContiguousLeaf {
                ptr: pointer,
                count: work.per_destination,
                block,
                kind: work.kind,
            })
        });
    }

    mapped_blocks(work, destination, span, coords)
}

fn mapped_blocks(
    work: &SumWork<'_>,
    destination: usize,
    span: BlockSpan,
    coords: &mut [usize],
) -> f32 {
    if work.per_destination == 0 {
        return 0.0;
    }

    if work.seed_repeat {
        let offset = work.axes.offset(AxisPlace {
            layout: work.layout,
            dest: destination,
            step: 0,
            coords,
        });
        // SAFETY: the offset is a layout-proven aligned f32; the seed does not depend on step.
        let seed = unsafe { work.source.add(offset).cast::<f32>().read() };
        return crate::ops::shared::canonical::repeated_span(seed, work.per_destination, span);
    }

    let start = span.lo.saturating_mul(BLOCK);
    let mut offset = work.axes.offset(AxisPlace {
        layout: work.layout,
        dest: destination,
        step: start,
        coords,
    });
    let mut next = start;

    reduce_blocks((span.lo, span.hi), |block| {
        strided_block(work.per_destination, block, |step| {
            if step != next {
                offset = work.axes.offset(AxisPlace {
                    layout: work.layout,
                    dest: destination,
                    step,
                    coords,
                });
                next = step;
            }

            // SAFETY: offset is a layout-proven initialized f32; leases outlive the join.
            let seed = unsafe { work.source.add(offset).cast::<f32>().read() };
            let value = seed;
            offset = work.axes.advance_step(work.layout, coords, offset);
            next += 1;
            value
        })
    })
}

fn note_worker(work: &SumWork<'_>, rank: usize) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    if work.panic_after_admit && rank == 0 {
        panic!("adjoint worker");
    }
}

fn uniform_seed(work: &SumWork<'_>) -> f32 {
    // SAFETY: a uniform seed is one aligned f32 at the layout's byte offset.
    unsafe {
        work.source
            .add(work.layout.byte_offset())
            .cast::<f32>()
            .read()
    }
}

/// Writes `sum`, the reduction of a uniform seed, to every destination.
pub(in crate::ops::shared) fn fill_value(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    sum: f32,
) -> Result<(), TensorError> {
    let workers = configuration.workers().max(1) as usize;

    if work.destination_count >= workers && workers > 1 {
        return grant.run(move |rank| {
            note_worker(work, rank);
            let (start, end) = partition_contiguous(work.destination_count, rank, workers);
            write_fill(work, start, end, sum);
        });
    }

    let serial = grant.exact_team(grant.client(), 1)?;
    serial.run(|rank| {
        note_worker(work, rank);
        if rank == 0 {
            write_fill(work, 0, work.destination_count, sum);
        }
    })
}

fn write_fill(work: &SumWork<'_>, start: usize, end: usize, sum: f32) {
    for destination in start..end {
        // SAFETY: destination partitions are disjoint and the owner joins before publication.
        unsafe { work.destination.add(destination).write(sum) }
    }
}

fn isa_lane(kind: LeafKind) -> IsaLane {
    match kind {
        LeafKind::Scalar => IsaLane::Scalar,
        LeafKind::Sse => IsaLane::Sse,
        LeafKind::Avx2 => IsaLane::Avx2,
        LeafKind::Avx512 => IsaLane::Avx512,
    }
}

pub(in crate::ops::shared) fn layout_numel(shape: &[usize]) -> usize {
    if shape.is_empty() {
        1
    } else if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}

pub(in crate::ops::shared) struct SumWork<'a> {
    pub(in crate::ops::shared) source: *const u8,
    pub(in crate::ops::shared) destination: *mut f32,
    pub(in crate::ops::shared) layout: &'a Layout,
    pub(in crate::ops::shared) axes: ReduceAxes,
    pub(in crate::ops::shared) map: SumMap<'a>,
    pub(in crate::ops::shared) per_destination: usize,
    pub(in crate::ops::shared) destination_count: usize,
    /// The target has the source's shape: each destination is its one contribution and a
    /// sum would only lose a zero's sign.
    pub(in crate::ops::shared) single: bool,
    pub(in crate::ops::shared) packed: bool,
    pub(in crate::ops::shared) seed_repeat: bool,
    pub(in crate::ops::shared) uniform: bool,
    pub(in crate::ops::shared) dest_stride: isize,
    pub(in crate::ops::shared) kind: LeafKind,
    pub(in crate::ops::shared) panic_after_admit: bool,
}

// SAFETY: the owner joins before dropping any source lease or publishing `destination`.
unsafe impl Send for SumWork<'_> {}
// SAFETY: ranks only read sources and write disjoint partial slots or output destinations.
unsafe impl Sync for SumWork<'_> {}
