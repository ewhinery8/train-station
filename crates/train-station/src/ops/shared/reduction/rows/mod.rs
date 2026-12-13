//! Canonical sum walkers: one full reduce and one per output row.

use crate::error::TensorError;
use crate::kernel::{ConfigurationQuery, ConfigurationSet, KernelCall};
use crate::layout::Layout;
use crate::ops::shared::canonical::{
    BLOCK, BlockSpan, ContiguousLeaf, LeafKind, block_spans, combine_planned, contiguous_block,
    reduce_blocks, spans_cover, strided_block,
};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::span::LayoutWalk;

/// Leaf, whether outputs are means, and the per-output finish (`finish(total,
/// reduced_extent)`) of the walks that publish one total at a time. `mean` and `finish`
/// name the same result: the lane kernels divide by the reduced extent themselves.
pub(crate) struct RowJob {
    pub kind: LeafKind,
    pub mean: bool,
    pub finish: fn(f32, usize) -> f32,
}

/// `set` for an F32 reduction through [`map_rows`]: [`fed_schedules`], except that the
/// reduction of a whole input to one output takes the whole-sum leaf there, not the lane
/// kernels, and keeps every schedule.
pub(crate) fn row_schedules(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    set: ConfigurationSet,
) -> ConfigurationSet {
    let signature = query.signature();
    let whole = signature
        .outputs
        .first()
        .is_some_and(|output| output.layout.numel() == 1);

    if whole {
        set
    } else {
        fed_schedules::<f32>(options, query, set)
    }
}

/// Sum each output with [`RowJob::finish`].
pub(crate) fn map_rows(
    call: &mut KernelCall<'_>,
    plan: &Reduction,
    job: RowJob,
) -> Result<(), TensorError> {
    if crate::ops::shared::half_reduce::is_half(call.inputs()[0].spec().dtype) {
        return crate::ops::shared::half_reduce::rows(call, plan, job.finish);
    }

    let RowJob { kind, mean, finish } = job;
    let count = plan.output_count();

    if count == 0 {
        return Ok(());
    }

    let extent = plan.reduced_extent();
    let output = {
        let slot = &mut call.outputs()[0];
        SharedOut {
            ptr: slot.as_mut_ptr(),
            base: slot.spec().layout.byte_offset(),
        }
    };

    if extent == 0 || (count == 1 && call.inputs()[0].spec().layout.numel() == extent) {
        let total = if extent == 0 {
            0.0
        } else {
            reduce_input(call, kind)?
        };
        let value = finish(total, extent);

        for index in 0..count {
            output.store(index, value);
        }
        return Ok(());
    }

    let input = call.inputs()[0];
    let view = RowView {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan,
        kind,
        extent,
    };

    let (workers, chunk_exp) = schedule(call);
    // At most half as many packed rows as the team can feed: each row's blocks split across
    // the team below. Every other packed reduction goes to the lane kernels.
    let few =
        2 * count <= packed::team(call, view.layout.numel() * 4) && plan.packed_suffix(view.layout);
    if !few && reduce_packed::<f32>(call, plan, (kind, mean))? {
        return Ok(());
    }

    if count >= workers as usize {
        split_rows(
            call,
            &view,
            RowSplit {
                output,
                count,
                workers,
                finish,
            },
        )
    } else {
        for row in 0..count {
            let total = parallel_row(call, &view, (row, (workers, chunk_exp)))?;
            output.store(row, finish(total, extent));
        }
        Ok(())
    }
}

struct RowSplit {
    output: SharedOut,
    count: usize,
    workers: u32,
    finish: fn(f32, usize) -> f32,
}

fn split_rows(
    call: &KernelCall<'_>,
    view: &RowView<'_>,
    split: RowSplit,
) -> Result<(), TensorError> {
    let RowSplit {
        output,
        count,
        workers,
        finish,
    } = split;

    let team = (workers as usize).clamp(1, count);
    let view = *view;

    call.run_ranked(team, move |rank| {
        let start = rank * count / team;
        let end = (rank + 1) * count / team;
        for row in start..end {
            let value = finish(serial_row(&view, row), view.extent);
            output.store(row, value);
        }
    })
}

#[derive(Clone, Copy)]
struct SharedOut {
    ptr: *mut u8,
    base: usize,
}
// SAFETY: the pointer addresses the output lease, which outlives the join.
unsafe impl Send for SharedOut {}
// SAFETY: ranks write disjoint output elements.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    fn store(self, index: usize, value: f32) {
        let offset = self.base.wrapping_add(index.wrapping_mul(4));
        // SAFETY: `index` belongs to this rank and the output is exclusive f32.
        unsafe { self.ptr.add(offset).cast::<f32>().write(value) }
    }
}

#[derive(Clone, Copy)]
struct RowView<'a> {
    ptr: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    kind: LeafKind,
    extent: usize,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl Send for RowView<'_> {}
// SAFETY: workers only read the input.
unsafe impl Sync for RowView<'_> {}

fn schedule(call: &KernelCall<'_>) -> (u32, u32) {
    let workers = call
        .configuration()
        .map(|configuration| configuration.workers())
        .unwrap_or(1)
        .max(1);
    let chunk_exp = call
        .configuration()
        .map(|configuration| u32::from(configuration.tile_k()))
        .unwrap_or(0);
    (workers, chunk_exp)
}

fn serial_row(view: &RowView<'_>, row: usize) -> f32 {
    if contiguous_row(view, row) {
        let origin = view.plan.element_offset(view.layout, (row, 0));
        let ptr = view.ptr.wrapping_add(origin).cast::<f32>();
        return reduce_blocks((0, view.extent.div_ceil(BLOCK)), |block| {
            contiguous_block(ContiguousLeaf {
                ptr,
                count: view.extent,
                block,
                kind: view.kind,
            })
        });
    }

    loaded_blocks(
        view,
        row,
        BlockSpan {
            lo: 0,
            hi: view.extent.div_ceil(BLOCK),
        },
    )
}

fn contiguous_row(view: &RowView<'_>, row: usize) -> bool {
    if view.extent == 0 {
        return false;
    }

    let origin = view.plan.element_offset(view.layout, (row, 0));

    if !origin.is_multiple_of(4) {
        return false;
    }
    if view.plan.packed_suffix(view.layout) {
        return true;
    }
    if view.plan.reduced().len() != 1 {
        return false;
    }

    let axis = view.plan.reduced()[0];
    view.layout.byte_strides().get(axis).copied().unwrap_or(0) == 4
}

fn parallel_row(
    call: &KernelCall<'_>,
    view: &RowView<'_>,
    job: (usize, (u32, u32)),
) -> Result<f32, TensorError> {
    let (row, (workers, chunk_exp)) = job;
    let blocks = view.extent.div_ceil(BLOCK);
    let team = if spans_cover(blocks, workers, chunk_exp) {
        workers
    } else {
        1
    };

    let (spans, count) = block_spans(blocks, team, chunk_exp);

    if count <= 1 {
        return Ok(if count == 1 {
            span_sum(view, row, spans[0])
        } else {
            0.0
        });
    }

    let mut parts = [(0usize, 0usize, 0.0f32); 4];
    let slots = PartialSlots(parts.as_mut_ptr());
    let view = *view;

    call.run_ranked(count, move |rank| {
        if rank >= count {
            return;
        }
        let span = spans[rank];
        let sum = span_sum(&view, row, span);
        // SAFETY: this rank owns `slots[rank]`.
        unsafe { slots.write(rank, (span.lo, span.hi, sum)) }
    })?;

    Ok(combine_planned(blocks, &parts[..count]))
}

fn span_sum(view: &RowView<'_>, row: usize, span: BlockSpan) -> f32 {
    if contiguous_row(view, row) {
        let origin = view.plan.element_offset(view.layout, (row, 0));
        let ptr = view.ptr.wrapping_add(origin).cast::<f32>();
        return reduce_blocks((span.lo, span.hi), |block| {
            contiguous_block(ContiguousLeaf {
                ptr,
                count: view.extent,
                block,
                kind: view.kind,
            })
        });
    }

    loaded_blocks(view, row, span)
}

fn loaded_blocks(view: &RowView<'_>, row: usize, span: BlockSpan) -> f32 {
    let ptr = view.ptr;
    let plan = view.plan;
    let layout = view.layout;
    if let Some(total) = stepped::stepped_blocks(view, row, span) {
        return total;
    }

    reduce_blocks((span.lo, span.hi), |block| {
        strided_block(view.extent, block, |index| {
            let offset = plan.element_offset(layout, (row, index));
            // SAFETY: `offset` is a logical element of the realized input.
            unsafe { ptr.add(offset).cast::<f32>().read() }
        })
    })
}

/// Canonical sum of every logical input element.
pub(crate) fn reduce_input(call: &mut KernelCall<'_>, kind: LeafKind) -> Result<f32, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    let input = call.inputs()[0];
    let layout = input.spec().layout;
    let n = layout.numel();

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers())
        .unwrap_or(1)
        .max(1);
    let chunk_exp = call
        .configuration()
        .map(|configuration| u32::from(configuration.tile_k()))
        .unwrap_or(0);

    let blocks = if n == 0 { 0 } else { n.div_ceil(1024) };
    let team = if spans_cover(blocks, workers, chunk_exp) {
        workers
    } else {
        1
    };

    let (spans, count) = block_spans(blocks, team, chunk_exp);

    let view = SumView {
        ptr: input.as_ptr(),
        n,
        kind,
        contiguous: layout.is_contiguous() && layout.element_stride() == 4,
        layout,
    };

    if count <= 1 {
        return Ok(if count == 1 {
            reduce_span(&view, spans[0])
        } else {
            0.0
        });
    }

    let mut parts = [(0usize, 0usize, 0.0f32); 4];
    let slots = PartialSlots(parts.as_mut_ptr());

    call.run_ranked(count, move |rank| {
        if rank >= count {
            return;
        }
        let span = spans[rank];
        let sum = reduce_span(&view, span);
        // SAFETY: this rank owns `slots[rank]`; `run_ranked` joins before the owner reads.
        unsafe { slots.write(rank, (span.lo, span.hi, sum)) }
    })?;

    Ok(combine_planned(blocks, &parts[..count]))
}

struct SumView<'a> {
    ptr: *const u8,
    n: usize,
    kind: LeafKind,
    contiguous: bool,
    layout: &'a Layout,
}

// SAFETY: the owner joins the team before dropping the input lease.
unsafe impl Send for SumView<'_> {}
// SAFETY: workers only read the input; each writes a distinct partial slot.
unsafe impl Sync for SumView<'_> {}

#[derive(Clone, Copy)]
struct PartialSlots(*mut (usize, usize, f32));
// SAFETY: the pointer addresses the owner's stack array, which outlives the join.
unsafe impl Send for PartialSlots {}
// SAFETY: ranks write disjoint slots and the owner reads only after the join.
unsafe impl Sync for PartialSlots {}

impl PartialSlots {
    /// # Safety
    /// `rank` is this worker's slot and no other worker writes it.
    unsafe fn write(self, rank: usize, value: (usize, usize, f32)) {
        // SAFETY: caller owns this slot for the duration of the write.
        unsafe { self.0.add(rank).write(value) }
    }
}

fn reduce_span(view: &SumView<'_>, span: BlockSpan) -> f32 {
    if view.contiguous {
        let ptr = view
            .ptr
            .wrapping_add(view.layout.byte_offset())
            .cast::<f32>();
        return reduce_blocks((span.lo, span.hi), |block| {
            contiguous_block(ContiguousLeaf {
                ptr,
                count: view.n,
                block,
                kind: view.kind,
            })
        });
    }

    let mut cursor = LayoutWalk::prepare(view.layout);
    let ptr = view.ptr;
    reduce_blocks((span.lo, span.hi), |block| {
        cursor.seek(block * BLOCK);
        strided_block(view.n, block, |_| {
            let offset = cursor.offset();
            // SAFETY: each logical index is a layout-proven initialized f32 start.
            let value = unsafe { ptr.add(offset).cast::<f32>().read() };
            cursor.advance();
            value
        })
    })
}

mod adjacent;
mod packed;
mod stepped;
pub(crate) use packed::{fed_schedules, reduce_packed};
#[cfg(test)]
mod tests;
