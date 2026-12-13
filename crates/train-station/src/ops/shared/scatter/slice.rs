//! Unit-step slice adjoint. ATen `slice_backward` `step != 1` is outside this function.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, KernelConfiguration, elementwise_candidates, partition_contiguous,
};
use crate::layout::Layout;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_dense, elementwise_force, prefer_schedule, publish_checked,
    take_adjoint_panic,
};
use crate::runtime::{Runtime, TeamGrant};
use crate::tensor::Tensor;

use crate::ops::shared::INLINE_RANK;

/// Unit-step slice scatter. `source_pointer` stays valid until this returns.
pub(crate) struct ScatterRequest<'a> {
    pub source: &'a Tensor,
    pub source_pointer: *const u8,
    pub parent_shape: &'a [usize],
    pub dim: usize,
    pub start: usize,
    pub end: usize,
}

/// Scatter `gy` into a checked parent gradient. Extents are proved here.
///
/// # Errors
///
/// [`ErrorKind::Shape`] when the window does not match the parent.
/// [`ErrorKind::Catalog`] when no schedule fits the grant.
pub(crate) fn scatter_pooled(request: ScatterRequest<'_>) -> Result<Tensor, TensorError> {
    let ScatterRequest {
        source,
        source_pointer,
        parent_shape,
        dim,
        start,
        end,
    } = request;

    let layout = source.layout();
    let window = Window { dim, start, end };

    reject_extents(layout.shape(), parent_shape, window)?;

    let runtime = source.value().runtime();
    let mut checked = checkout_dense(runtime, parent_shape, source.value().dtype())?;
    let parent_count = checked.layout.numel();
    let destination = checked.allocation.as_mut_ptr();
    let axes = ParentAxes::new(parent_shape, window);

    let mut inline = [0usize; INLINE_RANK];
    let spilled = stride_storage(parent_shape, &mut inline);
    let parent_strides = if let Some(strides) = spilled.as_deref() {
        strides
    } else {
        &inline[..parent_shape.len()]
    };

    let work = ScatterWork {
        source: source_pointer,
        destination,
        width: source.dtype().width(),
        layout,
        parent_strides,
        parent_count,
        axes,
        panic_after_admit: take_adjoint_panic(),
    };

    let schedule = scatter_schedule(
        runtime,
        (parent_count, layout.numel()),
        source.dtype().width(),
    )?;

    crate::ops::shared::adjoint::schedule::bind_and_run(
        ScheduleBind {
            runtime,
            preferred: schedule.preferred,
            candidates: schedule.stored(),
            forced: elementwise_force(runtime),
            kernel_name: "scatter_slice_cpu",
            kernel_version: "1.0.0",
        },
        |grant, bound| run_scatter(grant, bound, &work),
    )?;

    Ok(publish_checked(runtime, checked))
}

fn reject_extents(gy: &[usize], parent: &[usize], window: Window) -> Result<(), TensorError> {
    let Window { dim, start, end } = window;

    if gy.len() != parent.len() || dim >= parent.len() || end < start {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "slice adjoint rank does not match the parent",
        ));
    }

    if end > parent[dim] || gy[dim] != end - start {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "slice adjoint window does not match the cotangent",
        ));
    }

    if gy
        .iter()
        .zip(parent)
        .enumerate()
        .any(|(axis, (&left, &right))| axis != dim && left != right)
    {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "slice adjoint axis does not match the parent",
        ));
    }

    Ok(())
}

struct ScatterSchedule {
    preferred: KernelConfiguration,
    candidates: [KernelConfiguration; 8],
    length: usize,
}

impl ScatterSchedule {
    fn stored(&self) -> &[KernelConfiguration] {
        &self.candidates[..self.length]
    }
}

fn scatter_schedule(
    runtime: &Runtime,
    counts: (usize, usize),
    width: usize,
) -> Result<ScatterSchedule, TensorError> {
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;

    let (parent_count, gy_count) = counts;
    let writes = (parent_count as u64).saturating_mul(width as u64);
    let reads = (gy_count as u64).saturating_mul(width as u64);
    let issued = writes.saturating_add(reads);

    let set = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: crate::kernel::LiveSpan::Packed,
        numel: parent_count,
        worker_limit,
        flops_per_element: 1,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: writes,
        dtype_bytes: width as u16,
        proposal: Proposal::SEED,
    });

    let mut candidates = [KernelConfiguration::OPAQUE; 8];
    let mut length = 0usize;
    for candidate in set.as_slice() {
        candidates[length] = *candidate;
        length += 1;
    }

    if length == 0 {
        return Err(TensorError::new(
            ErrorKind::Catalog,
            "no configuration fits the grant",
        ));
    }

    let stored = &candidates[..length];
    Ok(ScatterSchedule {
        preferred: prefer_schedule(stored),
        candidates,
        length,
    })
}

fn run_scatter(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &ScatterWork<'_>,
) -> Result<(), TensorError> {
    let workers = configuration.workers().max(1) as usize;
    let exact = grant.exact_team(grant.client(), workers)?;

    exact.run(move |rank| {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();

        if work.panic_after_admit && rank == 0 {
            panic!("adjoint worker");
        }

        zero_complement(work, rank, workers);
        write_window(work, rank, workers);
    })
}

fn zero_complement(work: &ScatterWork<'_>, rank: usize, workers: usize) {
    let (start, end) = partition_contiguous(work.parent_count, rank, workers);
    let row = work.axes.row;

    if start >= end || row == 0 {
        return;
    }

    let axes = work.axes;
    let mut outer = start / row;
    let last = (end - 1) / row;
    let before = axes.start * axes.inner;
    let after = axes.end * axes.inner;
    let mut row_begin = outer * row;

    while outer <= last {
        let limit = (start, end);
        zero_clipped(
            (work.destination, work.width),
            (row_begin, row_begin + before),
            limit,
        );
        zero_clipped(
            (work.destination, work.width),
            (row_begin + after, row_begin + row),
            limit,
        );

        outer += 1;
        row_begin += row;
    }
}

fn zero_clipped(
    (destination, width): (*mut u8, usize),
    span: (usize, usize),
    limit: (usize, usize),
) {
    let (lo, hi) = span;
    let (start, end) = limit;
    let from = lo.max(start);
    let to = hi.min(end);

    if from >= to {
        return;
    }

    // SAFETY: the clipped span is inside this rank's parent partition and outside the window.
    unsafe {
        destination
            .add(from * width)
            .write_bytes(0, (to - from) * width)
    }
}

fn write_window(work: &ScatterWork<'_>, rank: usize, workers: usize) {
    let numel = work.layout.numel();
    let (start, end) = partition_contiguous(numel, rank, workers);

    if start >= end {
        return;
    }

    let shape = work.layout.shape();
    let mut inline = [0usize; INLINE_RANK];
    let mut heap = Vec::new();
    let coords = if shape.len() <= INLINE_RANK {
        &mut inline[..shape.len()]
    } else {
        heap.resize(shape.len(), 0);
        heap.as_mut_slice()
    };

    decode(start, shape, coords);
    let source = byte_offset(work.layout, coords);
    let parent = parent_slot(coords, work.axes, work.parent_strides);

    let mut walk = Walk {
        coords,
        shape,
        source_strides: work.layout.byte_strides(),
        parent_strides: work.parent_strides,
        source,
        parent,
    };

    let mut index = start;
    loop {
        // SAFETY: source is one initialized element, parent is this rank's exclusive
        // packed slot; distinct allocations and the dtype fixes width.
        unsafe {
            std::ptr::copy_nonoverlapping(
                work.source.add(walk.source),
                work.destination.add(walk.parent * work.width),
                work.width,
            );
        }

        index += 1;
        if index == end {
            break;
        }
        step(&mut walk);
    }
}

struct Walk<'a> {
    coords: &'a mut [usize],
    shape: &'a [usize],
    source_strides: &'a [isize],
    parent_strides: &'a [usize],
    source: usize,
    parent: usize,
}

#[inline]
fn decode(mut index: usize, shape: &[usize], coords: &mut [usize]) {
    for axis in (0..shape.len()).rev() {
        let size = shape[axis];
        coords[axis] = index % size;
        index /= size;
    }
}

#[inline]
fn step(walk: &mut Walk<'_>) {
    for axis in (0..walk.shape.len()).rev() {
        let next = walk.coords[axis] + 1;
        if next < walk.shape[axis] {
            walk.coords[axis] = next;
            walk.source = walk.source.wrapping_add_signed(walk.source_strides[axis]);
            walk.parent += walk.parent_strides[axis];
            return;
        }

        let rewind = walk.source_strides[axis].wrapping_mul(walk.coords[axis] as isize);
        walk.source = walk.source.wrapping_sub_signed(rewind);
        walk.parent -= walk.coords[axis] * walk.parent_strides[axis];
        walk.coords[axis] = 0;
    }
}

#[inline]
fn byte_offset(layout: &Layout, coords: &[usize]) -> usize {
    let strides = layout.byte_strides();
    let mut offset = layout.byte_offset();

    for axis in 0..coords.len() {
        offset = offset.wrapping_add_signed((coords[axis] as isize).wrapping_mul(strides[axis]));
    }

    offset
}

#[inline]
fn parent_slot(coords: &[usize], axes: ParentAxes, strides: &[usize]) -> usize {
    let mut index = 0usize;

    for axis in 0..coords.len() {
        let coord = if axis == axes.dim {
            coords[axis] + axes.start
        } else {
            coords[axis]
        };
        index += coord * strides[axis];
    }

    index
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Window {
    dim: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ParentAxes {
    dim: usize,
    start: usize,
    end: usize,
    inner: usize,
    row: usize,
}

impl ParentAxes {
    #[inline]
    fn new(shape: &[usize], window: Window) -> Self {
        let Window { dim, start, end } = window;
        let inner = product(&shape[dim + 1..]);
        Self {
            dim,
            start,
            end,
            inner,
            row: shape[dim] * inner,
        }
    }
}

#[inline]
fn product(axes: &[usize]) -> usize {
    let mut value = 1usize;
    for &axis in axes {
        value *= axis;
    }
    value
}

fn stride_storage(shape: &[usize], inline: &mut [usize; INLINE_RANK]) -> Option<Vec<usize>> {
    if shape.len() <= INLINE_RANK {
        element_strides(shape, &mut inline[..shape.len()]);
        None
    } else {
        let mut spilled = vec![0usize; shape.len()];
        element_strides(shape, &mut spilled);
        Some(spilled)
    }
}

fn element_strides(shape: &[usize], dest: &mut [usize]) {
    let mut stride = 1usize;
    for axis in (0..shape.len()).rev() {
        dest[axis] = stride;
        stride *= shape[axis];
    }
}

struct ScatterWork<'a> {
    source: *const u8,
    destination: *mut u8,
    width: usize,
    layout: &'a Layout,
    parent_strides: &'a [usize],
    parent_count: usize,
    axes: ParentAxes,
    panic_after_admit: bool,
}

// SAFETY: the owner joins before dropping the source lease or publishing `destination`.
unsafe impl Send for ScatterWork<'_> {}
// SAFETY: each parent slot is written by one rank. Window stores and complement stores are disjoint.
unsafe impl Sync for ScatterWork<'_> {}
