//! Half scatter-add keeps each destination chain in F32 until its final store.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::dtype::{Bf16, Element as IndexElement, F16};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, KernelOutcome, partition_contiguous};
use crate::ops::gather::index;
use crate::ops::shared::column_walk::{
    ColumnPointers, ColumnShape, Columns, IndexView, lowest_failure,
};
use crate::ops::shared::copy_tiles::{CopyPointers, copy_logical_range};
use crate::ops::shared::index_lines::{
    FirstFailure, nonempty_shape, nonempty_strides, out_of_range,
};

pub(in crate::ops::scatter_add) trait Element: Copy {
    fn widen(self) -> f32;
    fn narrow(value: f32) -> Self;
}

macro_rules! half {
    ($($element:ty),+ $(,)?) => {$(
        impl Element for $element {
            #[inline(always)]
            fn widen(self) -> f32 { self.to_f32() }
            #[inline(always)]
            fn narrow(value: f32) -> Self { Self::from_f32(value) }
        }
    )+};
}
half!(F16, Bf16);

pub(in crate::ops::scatter_add) fn run<E: Element>(
    call: &mut KernelCall<'_>,
    dim: usize,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[1].spec().layout.element_stride() == size_of::<i64>() {
        run_typed::<E, i64>(call, dim)
    } else {
        run_typed::<E, i32>(call, dim)
    }
}

#[allow(clippy::redundant_locals)] // keep raw pointers inside their Send/Sync owners
fn run_typed<E: Element, I: IndexElement + Into<i64>>(
    call: &mut KernelCall<'_>,
    dim: usize,
) -> Result<KernelOutcome, TensorError> {
    let [table, index, source] = [call.inputs()[0], call.inputs()[1], call.inputs()[2]];
    let output = call.outputs()[0].as_mut_ptr();
    let table_layout = table.spec().layout;
    let output_layout = call.outputs()[0].spec().layout;

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);
    let copy = CopyPointers {
        source: table.as_ptr(),
        output,
        width: size_of::<E>(),
    };

    call.run_ranked(workers, |rank| {
        let copy = copy;
        if rank < workers {
            let range = partition_contiguous(output_layout.numel(), rank, workers);
            if range.0 < range.1 {
                // SAFETY: supports proves the spans; ranks copy disjoint output elements.
                unsafe { copy_logical_range(table_layout, copy, range) };
            }
        }
    })?;

    if index.spec().layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let columns = Columns::new(&ColumnShape {
        operation: "scatter_add",
        dim,
        bound: nonempty_shape(output_layout.shape())[dim],
        shape: nonempty_shape(index.spec().shape()),
        strides: [
            nonempty_strides(index.spec().layout.byte_strides()),
            nonempty_strides(source.spec().layout.byte_strides()),
            nonempty_strides(output_layout.byte_strides()),
        ],
        bases: [
            index.spec().layout.byte_offset() as isize,
            source.spec().layout.byte_offset() as isize,
            0,
        ],
    });

    let pointers = ColumnPointers {
        index: index.as_ptr(),
        source: source.as_ptr(),
        target: output,
    };
    let first = FirstFailure::new();
    let starved = AtomicBool::new(false);

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let range = partition_contiguous(columns.columns, rank, workers);
        if range.0 == range.1 {
            return;
        }

        let mut scratch = Vec::new();
        if scratch.try_reserve_exact(columns.bound).is_err() {
            starved.store(true, Ordering::Relaxed);
            return;
        }
        scratch.resize(columns.bound, 0.0);

        // SAFETY: leases cover the walked spans; this rank owns these columns.
        unsafe { accumulate::<E, I>(&columns, (pointers, &first), (range, &mut scratch)) };
    })?;

    if starved.load(Ordering::Relaxed) {
        return Err(TensorError::new(
            ErrorKind::Allocation,
            "scatter_add(): accumulator allocation failed",
        ));
    }

    if first.get().is_some() {
        // SAFETY: every position addresses an initialized index of type I.
        return Err(unsafe {
            lowest_failure::<I>(
                "scatter_add",
                (dim, columns.bound),
                IndexView {
                    base: index.as_ptr(),
                    shape: nonempty_shape(index.spec().shape()),
                    strides: nonempty_strides(index.spec().layout.byte_strides()),
                    offset: index.spec().layout.byte_offset() as isize,
                },
            )
        });
    }

    Ok(KernelOutcome::Ready)
}

/// # Safety
/// The columns address initialized operands (type `I` for the index) and exclusive output slots.
/// Scratch covers the axis bound.
unsafe fn accumulate<E: Element, I: IndexElement + Into<i64>>(
    columns: &Columns,
    (pointers, first): (ColumnPointers, &FirstFailure),
    (range, scratch): ((usize, usize), &mut [f32]),
) {
    let mut walk = columns.walk(range.0);
    let steps = walk.steps();
    let [index_step, source_step, target_step] = columns.line_steps;
    let mut column = range.0;

    while column < range.1 {
        let run = walk.next(range.1 - column);
        for member in 0..run.len {
            let [index_at, source_at, target_at] =
                [0, 1, 2].map(|channel| run.offsets[channel] + member as isize * steps[channel]);
            // SAFETY: the caller proves the column spans and exclusive target ownership.
            unsafe {
                for (slot, accumulator) in scratch.iter_mut().enumerate() {
                    *accumulator = pointers
                        .target
                        .offset(target_at + slot as isize * target_step)
                        .cast::<E>()
                        .read_unaligned()
                        .widen();
                }

                for entry in 0..columns.line {
                    let value =
                        index::read::<I>(pointers.index, index_at + entry as isize * index_step);
                    if out_of_range(value, columns.bound) {
                        first.note((column + member) * columns.line + entry);
                        return;
                    }
                    scratch[value as usize] += pointers
                        .source
                        .offset(source_at + entry as isize * source_step)
                        .cast::<E>()
                        .read_unaligned()
                        .widen();
                }

                for (slot, &accumulator) in scratch.iter().enumerate() {
                    pointers
                        .target
                        .offset(target_at + slot as isize * target_step)
                        .cast::<E>()
                        .write_unaligned(E::narrow(accumulator));
                }
            }
        }

        column += run.len;
    }
}
