//! Monomorphized mapped reduction. Vector leaves keep the canonical lane tree.

#![allow(clippy::too_many_arguments)]

use crate::kernel::{KernelConfiguration, partition_contiguous};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::canonical;
use crate::ops::shared::canonical::reduce_blocks;
use crate::ops::shared::canonical::sum_axes::{AxisPlace, coords_mut};
use crate::ops::shared::canonical::sum_launch::{launch_div_right, launch_factor, launch_negate};
use crate::ops::shared::canonical::sum_map::{
    FACTOR_DIVIDE, FACTOR_MULTIPLY, PlaceGeom, SumMap, SumMapBody,
};
use crate::ops::shared::canonical::sum_to::SumWork;
use crate::ops::shared::canonical::{
    BLOCK, BlockSpan, block_spans, combine_planned, spans_cover, strided_block,
};
use crate::ops::shared::rank_slots::Slots;
use crate::runtime::TeamGrant;

/// Source walk of a mapped reduction, the `MODE` const of `run`: one coordinate walk per element.
pub(in crate::ops::shared) const WALK_SCALAR: u8 = 0;
/// Source walk: a packed suffix read as contiguous lanes.
pub(in crate::ops::shared) const WALK_PACKED: u8 = 1;
/// Source walk: a leading reduction read as rows of destinations.
pub(in crate::ops::shared) const WALK_ROW: u8 = 2;

pub(in crate::ops::shared) fn dispatch(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
) -> Result<(), crate::error::TensorError> {
    let geom = place_geom(work);
    match work.map {
        SumMap::Identity => {
            unreachable!("identity reductions stay on the canonical leaf")
        }
        SumMap::Negate => launch_negate(grant, configuration, work, geom),
        SumMap::Mul { layout, pointer } => {
            launch_factor::<FACTOR_MULTIPLY>(grant, configuration, work, (layout, pointer, geom))
        }
        SumMap::Div { layout, pointer } => {
            launch_factor::<FACTOR_DIVIDE>(grant, configuration, work, (layout, pointer, geom))
        }
        SumMap::DivRight {
            left_layout,
            left,
            right_layout,
            right,
        } => launch_div_right(
            grant,
            configuration,
            work,
            DivInputs {
                left_layout,
                left,
                right_layout,
                right,
                geom,
            },
        ),
    }
}

pub(in crate::ops::shared) struct DivInputs<'a> {
    pub(in crate::ops::shared) left_layout: &'a crate::layout::Layout,
    pub(in crate::ops::shared) left: *const u8,
    pub(in crate::ops::shared) right_layout: &'a crate::layout::Layout,
    pub(in crate::ops::shared) right: *const u8,
    pub(in crate::ops::shared) geom: PlaceGeom,
}

/// Whether the reduction reads rows of adjacent destinations (a leading reduction of a
/// contiguous source, or a row seed repeated over the leading axes).
pub(in crate::ops::shared) fn row_walk(work: &SumWork<'_>) -> bool {
    place_geom(work).row
}

fn place_geom(work: &SumWork<'_>) -> PlaceGeom {
    let aligned = work.layout.byte_offset().is_multiple_of(4);
    let broadcast_row = work.seed_repeat
        && aligned
        && work.axes.leading_axes(work.layout.rank())
        && (work.dest_stride == 0 || work.dest_stride == 4);
    let row = broadcast_row || (aligned && work.axes.leading_reduced(work.layout));
    let packed = aligned && !row && work.axes.packed_suffix(work.layout);

    PlaceGeom {
        row,
        packed,
        reduced_len: work.axes.reduced_count(),
        inner: work.destination_count,
        per_dest: work.per_destination,
        destinations: work.destination_count,
    }
}

pub(in crate::ops::shared) fn run<M: SumMapBody, const MODE: u8>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    body: M,
) -> Result<(), crate::error::TensorError> {
    let workers = configuration.workers().max(1) as usize;

    if work.single {
        return write_singles::<M, MODE>(grant, workers, work, body);
    }

    if MODE == WALK_ROW && work.destination_count >= workers {
        return grant.run(move |rank| {
            note(work, rank);
            let (start, end) = partition_contiguous(work.destination_count, rank, workers);
            canonical::sum_leaf::write_rows(body, work, start, end);
        });
    }

    if work.destination_count >= workers && workers > 1 {
        return grant.run(move |rank| {
            note(work, rank);
            let (start, end) = partition_contiguous(work.destination_count, rank, workers);
            let mut inline = [0usize; INLINE_RANK];
            let mut heap = Vec::new();
            let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

            for destination in start..end {
                let sum = full_sum::<M, MODE>(body, work, destination, coords);
                // SAFETY: the address is an aligned, initialized f32 in this reduction.
                unsafe { work.destination.add(destination).write(sum) }
            }
        });
    }

    let chunk_exp = u32::from(configuration.tile_k());
    let blocks = work.per_destination.div_ceil(BLOCK);

    if workers > 1 && spans_cover(blocks, workers as u32, chunk_exp) {
        let (spans, count) = block_spans(blocks, workers as u32, chunk_exp);
        return write_spans::<M, MODE>(grant, body, work, spans, count, blocks);
    }

    let serial = grant.exact_team(grant.client(), 1)?;
    serial.run(move |rank| {
        note(work, rank);
        if rank != 0 {
            return;
        }

        let mut inline = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

        for destination in 0..work.destination_count {
            let sum = full_sum::<M, MODE>(body, work, destination, coords);
            // SAFETY: the address is an aligned, initialized f32 in this reduction.
            unsafe { work.destination.add(destination).write(sum) }
        }
    })
}

/// A same-shape map: each destination is its one mapped contribution, so the sign of
/// a zero survives (a sum would start from `+0`).
fn write_singles<M: SumMapBody, const MODE: u8>(
    grant: &TeamGrant<'_>,
    workers: usize,
    work: &SumWork<'_>,
    body: M,
) -> Result<(), crate::error::TensorError> {
    let write = move |start: usize, end: usize| {
        let mut inline = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

        for destination in start..end {
            let value = single::<M, MODE>(body, work, destination, coords);
            // SAFETY: destination partitions are disjoint and the owner joins before publication.
            unsafe { work.destination.add(destination).write(value) }
        }
    };

    if work.destination_count >= workers && workers > 1 {
        return grant.run(move |rank| {
            note(work, rank);
            let (start, end) = partition_contiguous(work.destination_count, rank, workers);
            write(start, end);
        });
    }

    let serial = grant.exact_team(grant.client(), 1)?;
    serial.run(move |rank| {
        note(work, rank);
        if rank == 0 {
            write(0, work.destination_count);
        }
    })
}

fn single<M: SumMapBody, const MODE: u8>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
    coords: &mut [usize],
) -> f32 {
    if MODE == WALK_PACKED {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let seed = unsafe { source_f32(work).add(destination).read() };
        return body.single(body.focus(destination, 1).at_index(seed, 0));
    }

    if MODE == WALK_ROW {
        return canonical::sum_leaf::row_single(body, work, destination);
    }

    let offset = work.axes.offset(AxisPlace {
        layout: work.layout,
        dest: destination,
        step: 0,
        coords,
    });

    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    let seed = unsafe { work.source.add(offset).cast::<f32>().read() };
    body.single(body.scalar(seed, coords, work.layout.rank()))
}

fn write_spans<M: SumMapBody, const MODE: u8>(
    grant: &TeamGrant<'_>,
    body: M,
    work: &SumWork<'_>,
    spans: [BlockSpan; 4],
    count: usize,
    blocks: usize,
) -> Result<(), crate::error::TensorError> {
    if count == 0 {
        return Ok(());
    }

    let mut partials = vec![(0usize, 0usize, 0.0f32); work.destination_count * count];
    let slots = Slots::new(partials.as_mut_ptr());

    grant.run(move |rank| {
        note(work, rank);
        if rank >= count {
            return;
        }

        let mut inline = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coords = coords_mut(work.layout.rank(), &mut inline, &mut heap);

        for destination in 0..work.destination_count {
            let sum = span_sum::<M, MODE>(body, work, destination, spans[rank], coords);
            slots.write(
                destination * count + rank,
                (spans[rank].lo, spans[rank].hi, sum),
            );
        }
    })?;

    for destination in 0..work.destination_count {
        let start = destination * count;
        let total = body.total(combine_planned(blocks, &partials[start..start + count]));
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        unsafe { work.destination.add(destination).write(total) }
    }

    Ok(())
}

fn full_sum<M: SumMapBody, const MODE: u8>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
    coords: &mut [usize],
) -> f32 {
    if MODE == WALK_PACKED {
        let focused = body.focus(destination, work.per_destination);
        let pointer = source_f32(work).wrapping_add(destination * work.per_destination);
        return canonical::sum_leaf::packed_all(focused, pointer, work.per_destination, work.kind);
    }
    if MODE == WALK_ROW {
        return canonical::sum_leaf::row_all(body, work, destination);
    }

    body.total(scalar_blocks(
        body,
        work,
        destination,
        BlockSpan {
            lo: 0,
            hi: blocks_of(work),
        },
        coords,
    ))
}

fn span_sum<M: SumMapBody, const MODE: u8>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
    span: BlockSpan,
    coords: &mut [usize],
) -> f32 {
    if MODE == WALK_PACKED {
        let focused = body.focus(destination, work.per_destination);
        let pointer = source_f32(work).wrapping_add(destination * work.per_destination);
        return canonical::sum_leaf::packed_span(
            focused,
            pointer,
            work.per_destination,
            span,
            work.kind,
        );
    }
    if MODE == WALK_ROW {
        return canonical::sum_leaf::row_span(body, work, destination, span);
    }
    scalar_blocks(body, work, destination, span, coords)
}

pub(in crate::ops::shared) fn blocks_of(work: &SumWork<'_>) -> usize {
    work.per_destination.div_ceil(BLOCK)
}

pub(in crate::ops::shared) fn source_f32(work: &SumWork<'_>) -> *const f32 {
    work.source.wrapping_add(work.layout.byte_offset()).cast()
}

fn scalar_blocks<M: SumMapBody>(
    body: M,
    work: &SumWork<'_>,
    destination: usize,
    span: BlockSpan,
    coords: &mut [usize],
) -> f32 {
    if work.per_destination == 0 {
        return 0.0;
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

            // SAFETY: the address is an aligned, initialized f32 in this reduction.
            let seed = unsafe { work.source.add(offset).cast::<f32>().read() };
            let value = body.scalar(seed, coords, work.layout.rank());
            offset = work.axes.advance_step(work.layout, coords, offset);
            next += 1;
            value
        })
    })
}

fn note(work: &SumWork<'_>, rank: usize) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    if work.panic_after_admit && rank == 0 {
        panic!("adjoint worker");
    }
}
