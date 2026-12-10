//! Column-owned accumulation for the new value and index dtype cells.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::dtype::{Bf16, C64, C128, Element, F16, F32_DTYPE, I32_DTYPE, I64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::kernel::partition_contiguous;
use crate::ops::gather::{index, sum_element::SumElement};
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, bind_and_run, checkout_for, elementwise_force, prefer_schedule, publish_checked,
    zero_dense,
};
use crate::ops::shared::column_walk::{ColumnPointers, ColumnShape, Columns};
use crate::ops::shared::index_lines::{
    Channels, FirstFailure, Segments, index_error, nonempty_shape, nonempty_strides, out_of_range,
};
use crate::ops::shared::scatter::add_columns::{ColumnRequest, scatter_add_columns};
use crate::ops::shared::scatter::adjoint::schedules;
use crate::tensor::Tensor;

pub(in crate::ops) fn scatter(request: ColumnRequest<'_>) -> Result<Tensor, TensorError> {
    if request.gradient.dtype().identity() == F32_DTYPE.identity()
        && request.index.dtype().identity() == I64_DTYPE.identity()
    {
        return scatter_add_columns(request);
    }

    if request.index.dtype().identity() == I32_DTYPE.identity() {
        dispatch::<i32>(request)
    } else {
        dispatch::<i64>(request)
    }
}

fn dispatch<I: Element + Into<i64>>(request: ColumnRequest<'_>) -> Result<Tensor, TensorError> {
    match request.gradient.dtype().identity().name {
        "f32" => run::<I, f32>(request),
        "f64" => run::<I, f64>(request),
        "f16" => run::<I, F16>(request),
        "bf16" => run::<I, Bf16>(request),
        "c64" => run::<I, C64>(request),
        "c128" => run::<I, C128>(request),
        _ => unreachable!("only floating primals track gradients"),
    }
}

fn run<I: Element + Into<i64>, E: SumElement>(
    request: ColumnRequest<'_>,
) -> Result<Tensor, TensorError> {
    let gradient = request.gradient;
    let runtime = gradient.value().runtime();
    let mut checked = checkout_for::<E>(runtime, request.parent_shape, gradient.value().dtype())?;
    let elements = checked.layout.numel();

    if gradient.numel() == 0 {
        zero_dense(checked.allocation.as_mut_ptr(), elements * size_of::<E>());
        return Ok(publish_checked(runtime, checked));
    }

    let source_lease = Value::realize(gradient.value())?;
    let index_lease = Value::realize(request.index.value())?;

    let columns = Columns::new(&ColumnShape {
        operation: request.operation,
        dim: request.dim,
        bound: nonempty_shape(request.parent_shape)[request.dim],
        shape: nonempty_shape(gradient.shape()),
        strides: [
            request.index_strides,
            nonempty_strides(gradient.layout().byte_strides()),
            nonempty_strides(checked.layout.byte_strides()),
        ],
        bases: [
            request.index.layout().byte_offset() as isize,
            gradient.layout().byte_offset() as isize,
            0,
        ],
    });

    let pointers = ColumnPointers {
        index: index_lease.as_ptr(),
        source: source_lease.as_ptr(),
        target: checked.allocation.as_mut_ptr(),
    };
    run_columns::<I, E>(&request, &columns, (pointers, elements))?;

    Ok(publish_checked(runtime, checked))
}

#[allow(clippy::redundant_locals)] // retain pointer fields in their Send/Sync owner
fn run_columns<I: Element + Into<i64>, E: SumElement>(
    request: &ColumnRequest<'_>,
    columns: &Columns,
    target: (ColumnPointers, usize),
) -> Result<(), TensorError> {
    let runtime = request.gradient.value().runtime();
    let (pointers, elements) = target;
    let entries = request.gradient.numel();
    let issued = (entries as u64).saturating_mul((size_of::<I>() + 3 * size_of::<E>()) as u64);
    let list = schedules(runtime, issued, (entries, entries, columns.columns));
    let candidates = list.as_slice();
    let first = FirstFailure::new();
    let starved = AtomicBool::new(false);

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

            // Each column owns its destinations; zeroing joins before any sum.
            team.run(|rank| {
                let pointers = pointers;
                if rank < workers {
                    let (start, end) = partition_contiguous(elements, rank, workers);
                    // SAFETY: checkout is exclusive; ranks zero disjoint byte ranges.
                    zero_dense(
                        unsafe { pointers.target.add(start * size_of::<E>()) },
                        (end - start) * size_of::<E>(),
                    );
                }
            })?;

            team.run(|rank| {
                if rank >= workers {
                    return;
                }

                let range = partition_contiguous(columns.columns, rank, workers);
                let mut scratch = Vec::<E::Accumulator>::new();

                if E::WIDEN && range.0 < range.1 {
                    if scratch.try_reserve_exact(columns.bound).is_err() {
                        starved.store(true, Ordering::Relaxed);
                        return;
                    }
                    scratch.resize(columns.bound, E::Accumulator::default());
                }

                // SAFETY: leases cover every walked element, and these columns own their slots.
                unsafe { accumulate::<I, E>(columns, (pointers, &first), (range, &mut scratch)) };
            })?;

            if starved.load(Ordering::Relaxed) {
                return Err(TensorError::new(
                    ErrorKind::Allocation,
                    "indexed gradient scratch allocation failed",
                ));
            }

            if first.get().is_some() {
                return Err(lowest_failure::<I>(request, pointers.index));
            }

            Ok(())
        },
    )
}

/// # Safety
/// Columns address initialized I indices and E cotangents; zeroed target columns
/// in range are exclusive. Scratch covers the bound for widened accumulation.
unsafe fn accumulate<I: Element + Into<i64>, E: SumElement>(
    columns: &Columns,
    (pointers, first): (ColumnPointers, &FirstFailure),
    (range, scratch): ((usize, usize), &mut [E::Accumulator]),
) {
    let mut walk = columns.walk(range.0);
    let steps = walk.steps();
    let [index_line, source_line, target_line] = columns.line_steps;
    let mut column = range.0;

    while column < range.1 {
        let run = walk.next(range.1 - column);

        for member in 0..run.len {
            if E::WIDEN {
                scratch.fill(E::Accumulator::default());
            }

            let [index_at, source_at, target_at] = std::array::from_fn(|channel| {
                run.offsets[channel] + member as isize * steps[channel]
            });

            for entry in 0..columns.line {
                // SAFETY: every walked index is initialized as I.
                let value = unsafe {
                    index::read::<I>(pointers.index, index_at + entry as isize * index_line)
                };

                if out_of_range(value, columns.bound) {
                    first.note((column + member) * columns.line + entry);
                    continue;
                }

                // SAFETY: source geometry covers each entry; the checked value addresses
                // a zeroed target in this column. Native E and Accumulator have identical types.
                unsafe {
                    let source = pointers
                        .source
                        .offset(source_at + entry as isize * source_line)
                        .cast::<E>()
                        .read_unaligned()
                        .widen();

                    let slot = if E::WIDEN {
                        scratch.as_mut_ptr().add(value as usize)
                    } else {
                        pointers
                            .target
                            .offset(target_at + value as isize * target_line)
                            .cast::<E::Accumulator>()
                    };

                    slot.write_unaligned(slot.read_unaligned() + source);
                }
            }

            if E::WIDEN {
                for (entry, &sum) in scratch.iter().enumerate() {
                    // SAFETY: every slot along the bound belongs to this output column.
                    unsafe {
                        pointers
                            .target
                            .offset(target_at + entry as isize * target_line)
                            .cast::<E>()
                            .write_unaligned(E::narrow(sum))
                    };
                }
            }
        }

        column += run.len;
    }
}

fn lowest_failure<I: Element + Into<i64>>(
    request: &ColumnRequest<'_>,
    pointer: *const u8,
) -> TensorError {
    let mut walk = Segments::<1>::at(
        Channels {
            shape: nonempty_shape(request.gradient.shape()),
            strides: [request.index_strides],
            bases: [request.index.layout().byte_offset() as isize],
        },
        0,
    );

    let step = walk.steps()[0];
    let bound = nonempty_shape(request.parent_shape)[request.dim];
    let mut position = 0;

    while position < request.gradient.numel() {
        let run = walk.next(request.gradient.numel() - position);

        for entry in 0..run.len {
            // SAFETY: the realized index lease covers the same walk used by accumulation.
            let value =
                unsafe { index::read::<I>(pointer, run.offsets[0] + entry as isize * step) };
            if out_of_range(value, bound) {
                return index_error(request.operation, value, (request.dim, bound));
            }
        }

        position += run.len;
    }

    unreachable!("a failing index was recorded")
}
