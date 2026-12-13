//! Column scatter-add: the adjoint of `gather` and `index_select`.
//!
//! The gradient of a tensor-indexed read is `target[.., index[..], ..] += source[..]`
//! along one axis `dim`. A column is one position of the index shape with `dim`
//! removed. Two columns never address the same target slot, so ranks take
//! contiguous column ranges, and each rank adds a column's entries in ascending
//! order of `dim`. A slot therefore receives its additions in one fixed order
//! for every worker count: the result is bitwise identical across teams, and a
//! lone `-0` becomes `+0` like ATen's `scatter_add` into zeros.

use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, LiveSpan, elementwise_candidates, partition_contiguous,
};
use crate::layout::Layout;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, bind_and_run, checkout_f32, elementwise_force, prefer_schedule, publish_checked,
    zero_f32,
};
use crate::ops::shared::column_walk::{AddF32, ColumnJob, ColumnPointers, ColumnShape, Columns};
use crate::ops::shared::index_lines::{FirstFailure, nonempty_shape, nonempty_strides};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// One scatter-add of `gradient` into zeros of `parent_shape`.
///
/// The iteration shape is the gradient's shape (rank 0 counts as `[1]`). The
/// index element at each position, addressed by `index_strides` from the index
/// tensor's own offset, selects the slot along `dim`. Every gradient axis other
/// than `dim` must not exceed the parent's.
pub(crate) struct ColumnRequest<'a> {
    pub operation: &'static str,
    pub parent_shape: &'a [usize],
    pub dim: usize,
    pub gradient: &'a Tensor,
    pub index: &'a Tensor,
    pub index_strides: &'a [isize],
}

/// Scatter-add the gradient into a fresh zeroed parent gradient.
///
/// # Errors
///
/// [`ErrorKind::Index`](crate::ErrorKind::Index) for the lowest-position index outside the
/// parent's `dim` axis, identical for every team size. The checkout is
/// released unpublished.
pub(crate) fn scatter_add_columns(request: ColumnRequest<'_>) -> Result<Tensor, TensorError> {
    let gradient = request.gradient;
    let runtime = gradient.value().runtime();
    let mut checked = checkout_f32(runtime, request.parent_shape, gradient.value().dtype())?;
    let target = checked.allocation.as_mut_ptr();

    if gradient.numel() == 0 {
        zero_f32(target.cast::<f32>(), checked.layout.numel());
    } else {
        let columns = columns_of(&request, &checked.layout);
        let source_lease = Value::realize(gradient.value())?;
        let index_lease = Value::realize(request.index.value())?;

        let pointers = ColumnPointers {
            index: index_lease.as_ptr(),
            source: source_lease.as_ptr(),
            target,
        };

        run_columns(runtime, &columns, (pointers, checked.layout.numel()))?;
        drop(index_lease);
        drop(source_lease);
    }

    Ok(publish_checked(runtime, checked))
}

fn columns_of(request: &ColumnRequest<'_>, parent: &Layout) -> Columns {
    let layout = request.gradient.layout();
    Columns::new(&ColumnShape {
        operation: request.operation,
        dim: request.dim,
        bound: nonempty_shape(request.parent_shape)[request.dim],
        shape: nonempty_shape(request.gradient.shape()),
        strides: [
            request.index_strides,
            nonempty_strides(layout.byte_strides()),
            nonempty_strides(parent.byte_strides()),
        ],
        bases: [
            request.index.layout().byte_offset() as isize,
            layout.byte_offset() as isize,
            0,
        ],
    })
}

/// Targets of at least this many f32 (1 MiB) are zeroed by the team, so the
/// first touch of fresh pages is spread over the workers instead of one thread.
pub(crate) const PARALLEL_ZERO_MIN: usize = 1 << 18;

/// Zeroes the target, then scatters. `target` is `(pointers, target element count)`;
/// the zero pass joins before the first column is added.
#[allow(clippy::redundant_locals)] // the copy keeps the closure from capturing the raw target field
fn run_columns(
    runtime: &Runtime,
    columns: &Columns,
    target: (ColumnPointers, usize),
) -> Result<(), TensorError> {
    let (pointers, elements) = target;
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;

    let entries = columns.columns * columns.line;
    let issued = (entries as u64).saturating_mul(20);

    let schedules = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel: entries,
        worker_limit: worker_limit.min(columns.columns.clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 1,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: issued,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    });

    let candidates = schedules.as_slice();
    let first = FirstFailure::new();
    let job = ColumnJob {
        pointers,
        first: &first,
    };

    bind_and_run(
        ScheduleBind {
            runtime,
            preferred: prefer_schedule(candidates),
            candidates,
            forced: elementwise_force(runtime),
            kernel_name: "scatter_add_columns_cpu",
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;
            let team = grant.exact_team(grant.client(), workers)?;

            if workers > 1 && elements >= PARALLEL_ZERO_MIN {
                team.run(|rank| {
                    let pointers = pointers;
                    if rank >= workers {
                        return;
                    }

                    let range = partition_contiguous(elements, rank, workers);
                    // SAFETY: the checkout holds `elements` f32 and the ranges are disjoint.
                    zero_f32(
                        unsafe { pointers.target.cast::<f32>().add(range.0) },
                        range.1 - range.0,
                    );
                })?;
            } else {
                zero_f32(pointers.target.cast::<f32>(), elements);
            }

            team.run(|rank| {
                if rank >= workers {
                    return;
                }

                let range = partition_contiguous(columns.columns, rank, workers);

                if range.0 < range.1 {
                    // SAFETY: `run_columns`' caller established the operand contract.
                    unsafe { columns.write::<AddF32, i64>(&job, range) };
                }
            })?;

            match first.get() {
                // SAFETY: the key came from `add` over these operands.
                Some(key) => Err(unsafe { columns.failure(pointers.index, key) }),
                None => Ok(()),
            }
        },
    )
}
