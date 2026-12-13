//! Adjoints of the indexed writes `scatter` and `scatter_add`.
//!
//! - [`overwritten_base`]: the cotangent with `+0` at every destination the
//!   write overwrote (the base gradient of `scatter`).
//! - [`source_gradient`]: for each source element at an index position, the
//!   cotangent of its destination. `Last` routes it only to the *last logical
//!   writer* of a destination and `+0` to every overwritten write (`scatter`);
//!   `All` routes it to every occurrence (`scatter_add`). Source positions the
//!   index does not reach get `+0`.
//!
//! Both walk the same columns as the forward write, so a destination's writers
//! share one column and ranks never touch the same slot. The winner of a
//! destination is the first claim in a *descending* sweep of its column. A claim
//! is a stamp in a per-rank table tagged with the column's ordinal, so a
//! column needs no clearing pass.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::dtype::Element;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind};
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, LiveSpan, elementwise_candidates, partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::gather::index;
use crate::ops::scatter::backward::adjoint::{SourcePointers, Sweep, sweep, zero_columns};
use crate::runtime::{CPU_DEVICE, Runtime};
use crate::tensor::Tensor;

use super::add_columns::PARALLEL_ZERO_MIN;
use super::kernel::{scatter_fits, write_traffic};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, bind_and_run, checkout_dense, elementwise_force, prefer_schedule,
    publish_checked, zero_dense,
};
use crate::ops::shared::column_walk::{
    ColumnJob, ColumnPointers, ColumnShape, Columns, IndexView, lowest_failure,
};
use crate::ops::shared::copy_tiles::{CopyPointers, copy_logical_range};
use crate::ops::shared::index_lines::{FirstFailure, nonempty_shape, nonempty_strides};
use crate::ops::shared::scatter;
use crate::ops::shared::small::Small;

const F32_WIDTH: usize = size_of::<f32>();

/// Which writers of a destination receive its cotangent.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Routing {
    /// Only the last writer in ascending logical order; earlier writes were overwritten.
    Last,
    /// Every writer: the destination sums them.
    All,
}

/// The operands of an adjoint: the cotangent has the written tensor's shape.
#[derive(Clone, Copy)]
pub(crate) struct Adjoint<'a> {
    pub operation: &'static str,
    pub dim: usize,
    pub cotangent: &'a Tensor,
    pub index: &'a Tensor,
}

/// Schedules for a pass that moves `issued` bytes over `elements` outputs and
/// `entries` indexed entries, in `columns` columns.
pub(crate) fn schedules(
    runtime: &Runtime,
    issued: u64,
    sizes: (usize, usize, usize),
) -> crate::kernel::ConfigurationSet {
    schedules_for(runtime, (issued, F32_WIDTH), sizes)
}

/// As [`schedules`], for elements of `width` bytes: `traffic` is the issued bytes and the width.
fn schedules_for(
    runtime: &Runtime,
    traffic: (u64, usize),
    sizes: (usize, usize, usize),
) -> crate::kernel::ConfigurationSet {
    let (issued, width) = traffic;
    let (elements, entries, columns) = sizes;

    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;

    elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel: elements.max(entries),
        worker_limit: limit.min(columns.clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 1,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: issued,
        dtype_bytes: width as u16,
        proposal: Proposal::SEED,
    })
}

fn index_view(index: &Tensor, pointer: *const u8) -> IndexView<'_> {
    let layout = index.layout();
    IndexView {
        base: pointer,
        shape: layout.shape(),
        strides: nonempty_strides(layout.byte_strides()),
        offset: layout.byte_offset() as isize,
    }
}

/// The cotangent with `+0` at every destination of the write.
///
/// The cotangent is copied once and each indexed slot is then stored over, so a
/// `-0` or NaN at an untouched position is copied unchanged.
///
/// # Errors
///
/// [`ErrorKind::Index`] for the lowest row-major index outside the axis (the
/// forward may never have been realized); the checkout is released unpublished.
pub(crate) fn overwritten_base(request: Adjoint<'_>) -> Result<Tensor, TensorError> {
    if request.index.layout().element_stride() == size_of::<i64>() {
        overwritten_base_typed::<i64>(request)
    } else {
        overwritten_base_typed::<i32>(request)
    }
}

#[allow(clippy::redundant_locals)] // the copy keeps the closure from capturing the raw pointers
fn overwritten_base_typed<I: Element + Into<i64>>(
    request: Adjoint<'_>,
) -> Result<Tensor, TensorError> {
    let Adjoint {
        operation,
        dim,
        cotangent,
        index,
    } = request;

    let runtime = cotangent.value().runtime();
    let width = cotangent.dtype().width();
    let mut checked = checkout_dense(runtime, cotangent.shape(), cotangent.value().dtype())?;
    let output = checked.allocation.as_mut_ptr();
    let numel = checked.layout.numel();

    if numel == 0 {
        return Ok(publish_checked(runtime, checked));
    }

    let cotangent_lease = Value::realize(cotangent.value())?;
    let index_lease = Value::realize(index.value())?;
    let copy = CopyPointers {
        source: cotangent_lease.as_ptr(),
        output,
        width,
    };

    let cotangent_layout = cotangent.layout();
    let entries = index.numel();
    let shape = nonempty_shape(index.shape());
    let no_source = Small::<isize, INLINE_RANK>::filled(shape.len(), 0);
    let columns = (entries > 0).then(|| {
        Columns::new(&ColumnShape {
            operation,
            dim,
            bound: nonempty_shape(cotangent.shape())[dim],
            shape,
            strides: [
                nonempty_strides(index.layout().byte_strides()),
                no_source.as_slice(),
                nonempty_strides(checked.layout.byte_strides()),
            ],
            bases: [index.layout().byte_offset() as isize, 0, 0],
        })
    });

    let first = FirstFailure::new();
    let job = ColumnJob {
        pointers: ColumnPointers {
            index: index_lease.as_ptr(),
            source: index_lease.as_ptr(),
            target: output,
        },
        first: &first,
    };

    let issued = write_traffic(
        (numel * width) as u64,
        entries as u64,
        (width as u64, size_of::<I>() as u64, 0),
    );
    let list = schedules_for(
        runtime,
        (issued, width),
        (
            numel,
            entries,
            columns.as_ref().map_or(1, |walk| walk.columns),
        ),
    );
    let candidates = list.as_slice();

    bind_and_run(
        ScheduleBind {
            runtime,
            preferred: prefer_schedule(candidates),
            candidates,
            forced: elementwise_force(runtime),
            kernel_name: "scatter_base_adjoint_cpu",
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;
            let team = grant.exact_team(grant.client(), workers)?;

            team.run(|rank| {
                let copy = copy;
                if rank >= workers {
                    return;
                }

                let range = partition_contiguous(numel, rank, workers);

                if range.0 < range.1 {
                    // SAFETY: the checkout holds `numel` elements and the ranges are
                    // disjoint; the lease covers the cotangent's span.
                    unsafe { copy_logical_range(cotangent_layout, copy, range) };
                }
            })?;

            let Some(columns) = &columns else {
                return Ok(());
            };

            team.run(|rank| {
                if rank >= workers {
                    return;
                }

                let range = partition_contiguous(columns.columns, rank, workers);

                if range.0 < range.1 {
                    // SAFETY: the index fits the cotangent off the axis; every
                    // index is checked before a slot is formed and a column owns
                    // its slots. The source channel is never read.
                    unsafe { zero_columns::<I>(columns, &job, (range, width)) };
                }
            })?;

            if first.get().is_some() {
                // SAFETY: the index lease is realized and every position holds an index of type I.
                return Err(unsafe {
                    lowest_failure::<I>(
                        operation,
                        (dim, columns.bound),
                        index_view(index, index_lease.as_ptr()),
                    )
                });
            }

            Ok(())
        },
    )?;

    drop(index_lease);
    drop(cotangent_lease);

    Ok(publish_checked(runtime, checked))
}

/// The gradient of the source operand: `source_shape`, `+0` where the index
/// does not reach, else the cotangent of the element's destination as `routing` says.
///
/// # Errors
///
/// As [`overwritten_base`]; [`ErrorKind::Allocation`] when a rank's claim table cannot be allocated.
pub(crate) fn source_gradient(
    request: Adjoint<'_>,
    source_shape: &[usize],
    routing: Routing,
) -> Result<Tensor, TensorError> {
    if request.index.layout().element_stride() == size_of::<i64>() {
        source_gradient_typed::<i64>(request, source_shape, routing)
    } else {
        source_gradient_typed::<i32>(request, source_shape, routing)
    }
}

#[allow(clippy::redundant_locals)] // the copy keeps the closure from capturing the raw pointers
fn source_gradient_typed<I: Element + Into<i64>>(
    request: Adjoint<'_>,
    source_shape: &[usize],
    routing: Routing,
) -> Result<Tensor, TensorError> {
    let Adjoint {
        operation,
        dim,
        cotangent,
        index,
    } = request;

    let runtime = cotangent.value().runtime();
    let width = cotangent.dtype().width();
    let mut checked = checkout_dense(runtime, source_shape, cotangent.value().dtype())?;
    let output = checked.allocation.as_mut_ptr();
    let numel = checked.layout.numel();
    let entries = index.numel();

    if entries == 0 {
        zero_dense(output, numel * width);
        return Ok(publish_checked(runtime, checked));
    }

    let shape = nonempty_shape(index.shape());
    let whole = shape == nonempty_shape(source_shape);

    let cotangent_lease = Value::realize(cotangent.value())?;
    let index_lease = Value::realize(index.value())?;
    let columns = Columns::new(&ColumnShape {
        operation,
        dim,
        bound: nonempty_shape(cotangent.shape())[dim],
        shape,
        strides: [
            nonempty_strides(index.layout().byte_strides()),
            nonempty_strides(cotangent.layout().byte_strides()),
            nonempty_strides(checked.layout.byte_strides()),
        ],
        bases: [
            index.layout().byte_offset() as isize,
            cotangent.layout().byte_offset() as isize,
            0,
        ],
    });

    let pointers = SourcePointers {
        index: index_lease.as_ptr(),
        cotangent: cotangent_lease.as_ptr(),
        output,
        width,
    };

    let first = FirstFailure::new();
    let starved = AtomicBool::new(false);

    // The output written once, each index read once, and the cotangent slots read
    // (at most one per entry, at most the whole cotangent).
    let cotangent_bytes = (cotangent.numel() * width) as u64;
    let issued = ((numel * width) as u64)
        .saturating_add(entries as u64 * size_of::<I>() as u64)
        .saturating_add((entries as u64 * width as u64).min(cotangent_bytes));
    let list = schedules_for(runtime, (issued, width), (numel, entries, columns.columns));
    let candidates = list.as_slice();

    bind_and_run(
        ScheduleBind {
            runtime,
            preferred: prefer_schedule(candidates),
            candidates,
            forced: elementwise_force(runtime),
            kernel_name: "scatter_source_adjoint_cpu",
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;
            let team = grant.exact_team(grant.client(), workers)?;

            if !whole {
                if workers > 1 && numel >= PARALLEL_ZERO_MIN {
                    team.run(|rank| {
                        let pointers = pointers;
                        if rank >= workers {
                            return;
                        }

                        let range = partition_contiguous(numel, rank, workers);
                        // SAFETY: the checkout holds `numel` elements and the ranges are disjoint.
                        zero_dense(
                            unsafe { pointers.output.add(range.0 * width) },
                            (range.1 - range.0) * width,
                        );
                    })?;
                } else {
                    zero_dense(pointers.output, numel * width);
                }
            }

            team.run(|rank| {
                let pointers = pointers;
                if rank >= workers {
                    return;
                }

                let range = partition_contiguous(columns.columns, rank, workers);

                if range.0 < range.1 {
                    // SAFETY: the index fits the cotangent off the axis and the
                    // source covers the index; each column owns its output entries.
                    unsafe {
                        if width == F32_WIDTH {
                            scatter::sweep::sweep::<I>(
                                &columns,
                                scatter::sweep::Sweep {
                                    pointers: scatter::sweep::SourcePointers {
                                        index: pointers.index,
                                        cotangent: pointers.cotangent,
                                        output: pointers.output,
                                    },
                                    routing,
                                    first: &first,
                                    starved: &starved,
                                },
                                range,
                            )
                        } else {
                            sweep::<I>(
                                &columns,
                                Sweep {
                                    pointers,
                                    routing,
                                    first: &first,
                                    starved: &starved,
                                },
                                range,
                            )
                        }
                    };
                }
            })?;

            if starved.load(Ordering::Relaxed) {
                return Err(TensorError::new(
                    ErrorKind::Allocation,
                    format!("{operation}(): the claim table could not be allocated"),
                ));
            }

            if first.get().is_some() {
                // SAFETY: the index lease is realized and every position holds an index of type I.
                return Err(unsafe {
                    lowest_failure::<I>(
                        operation,
                        (dim, columns.bound),
                        index_view(index, index_lease.as_ptr()),
                    )
                });
            }

            Ok(())
        },
    )?;

    drop(index_lease);
    drop(cotangent_lease);

    Ok(publish_checked(runtime, checked))
}

/// The target-shape output spec shared by `scatter` and `scatter_add` after the
/// index and source checks.
pub(crate) fn infer_scatter(
    operation: &str,
    dim: usize,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    // Registration fixes three inputs on host dtypes and cpu.
    let (table, index, source) = (&inputs[0], &inputs[1], &inputs[2]);

    if index::width(index.dtype).is_none() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{operation} requires an i32 or i64 index"),
        ));
    }

    if source.dtype != table.dtype {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{operation} requires self and src of one dtype"),
        ));
    }

    if !scatter_fits((table.shape(), index.shape(), source.shape()), dim) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!(
                "{operation} index {:?} must have the rank of self {:?} and src {:?}, be no \
                 larger than self on any axis other than dimension {dim}, and no larger than \
                 src on any axis",
                index.shape(),
                table.shape(),
                source.shape(),
            ),
        ));
    }

    Ok(InferredOutputs::one(TensorSpec::new(
        table.dtype,
        Layout::from_shape(table.shape(), table.layout_ref().element_stride())?,
        CPU_DEVICE,
    )))
}

/// What a scatter-family derivative keeps: the index as data, and the layout of
/// each demanded input. The attributes are not consulted; the parameter lets an
/// operation name this function as its `RequestedDifferentiation::save`.
pub(crate) fn index_save<A>(
    _attributes: &A,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }

    match origin.ordinal() {
        1 => SaveKind::Tensor,
        ordinal if demand.contains(ordinal) => SaveKind::Layout,
        _ => SaveKind::None,
    }
}

/// The cotangent and the saved index of a scatter-family derivative.
pub(crate) fn cotangent_and_index<'a>(
    operation: &str,
    request: RequestedVjp<'a>,
) -> Result<(&'a Tensor, Tensor), TensorError> {
    let missing = |what: &str| TensorError::new(ErrorKind::Gradient, format!("{operation} {what}"));

    let seed = request
        .cotangents()
        .first()
        .ok_or_else(|| missing("cotangent is missing"))?;

    let index = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| missing("index is missing"))?
        .tensor()?;

    Ok((seed, index))
}
