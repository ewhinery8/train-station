//! `linear` as the transpose of `W Xᵀ` (`super::orient`).
//!
//! The product runs like any matmul whose left operand is the weight, into a scratch
//! matrix that holds one row per output feature. The scratch is then copied to the output
//! transposed, each element plus its feature's bias. Every output is the ascending-K chain
//! of its row and feature and one bias add, as in `X Wᵀ`.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, KernelConfiguration};
use crate::memory::{Allocation, AllocationRequest};
use crate::ops::shared::simd::Isa;

use super::cpu::partition_tiles;
use super::gemm::setup::schedule_from;
use super::gemm::{Gemm, launch};
use super::microkernel::GemmElement;
use crate::ops::{
    matmul::orient::{Facts, Projection, swapped},
    matmul::whole::{Step, Transposition},
};

/// Scratch elements the copy needs before the product's team shares it.
///
/// The team has just run the product, so its helpers are still polling and a launch onto
/// them costs about a microsecond; the caller runs every rank no helper has started. One
/// worker copies one to eight elements a nanosecond, so this many elements are 2 to 16
/// microseconds of copy: at least twice that launch at either end of the range. The copy
/// is one K-th of the product's work, so the floor cannot cost a call more than that
/// share whichever way it errs.
const TEAM_ELEMENTS: usize = 1 << 14;

/// Runs the call whose `X Wᵀ` is the one product `natural` as `W Xᵀ`.
///
/// A pool that cannot hold the scratch matrix leaves `X Wᵀ` to run where its operands lie.
pub(in crate::ops::matmul) fn run<T: GemmElement>(
    isa: Isa,
    call: &mut KernelCall<'_>,
    natural: &Gemm,
) -> Result<(), TensorError> {
    let (features, rows) = (natural.n, natural.rows);
    // The copy reads one adjacent bias element per feature; any other bias is laid out so
    // behind the scratch matrix.
    let adjacent = natural.bias.is_null() || natural.bias_stride == T::BYTES as isize;
    // The bytes the call's schedule declared for this product.
    let bytes = Projection::Transposed.scratch_bytes(&Facts::of(natural, T::BYTES, true));
    let Some(scratch) = checkout(call, bytes)? else {
        return launch::<T>(isa, call, Some(natural));
    };

    let product = scratch.as_ptr().cast_mut();
    let gemm = Gemm {
        out: product,
        out_off: 0,
        out_row: (rows * T::BYTES) as isize,
        out_n: T::BYTES as isize,
        bias: std::ptr::null(),
        bias_stride: 0,
        bias_off: 0,
        ..swapped(natural)
    };
    launch::<T>(isa, call, Some(&gemm))?;

    let bias = natural.bias.wrapping_add(natural.bias_off).cast::<T>();
    let bias = if natural.bias.is_null() || adjacent {
        bias
    } else {
        let row = product.cast::<T>().wrapping_add(features * rows);
        for feature in 0..features {
            // SAFETY: the bias holds an element for every feature at its stride, and the
            // scratch has a slot for each behind the product.
            unsafe {
                row.add(feature).write(
                    bias.byte_offset(feature as isize * natural.bias_stride)
                        .read(),
                );
            }
        }
        row.cast_const()
    };

    let job = Transposition {
        from: product.cast::<T>().cast_const(),
        from_row: gemm.out_row,
        to: call.outputs()[0]
            .as_mut_ptr()
            .wrapping_add(natural.out_off)
            .cast::<T>(),
        to_column: natural.out_row,
        rows: (0, features),
        columns: rows,
        bias,
    };
    publish::<T>(isa, call, &job)
}

/// The scratch matrix of `bytes`, or `None` when the pool cannot hold it.
fn checkout(call: &KernelCall<'_>, bytes: usize) -> Result<Option<Allocation>, TensorError> {
    let (Some(pool), Some(device)) = (call.pool(), call.device()) else {
        return Ok(None);
    };
    let locality = call
        .grant()
        .map_or(crate::memory::NumaLocation::Unknown, |grant| {
            grant.numa_location()
        });
    let request = AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes,
        alignment: 64,
        device,
    };

    match pool.checkout_preferred(&request, locality) {
        Ok(allocation) => Ok(Some(allocation)),
        Err(error) if error.kind() == ErrorKind::Allocation => Ok(None),
        Err(error) => Err(error),
    }
}

/// Copies the finished scratch product to the output, on the call's team when the copy
/// repays a launch. Workers take contiguous runs of features, whose outputs are disjoint.
fn publish<T: GemmElement>(
    isa: Isa,
    call: &mut KernelCall<'_>,
    job: &Transposition<T>,
) -> Result<(), TensorError> {
    let path = schedule_from::<T>(isa, call).micro;
    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;
    let features = job.rows.1;
    // Shares end on whole squares of the register transpose.
    let squares = features.div_ceil(SQUARE_ROWS);

    if workers <= 1 || features * job.columns < TEAM_ELEMENTS || squares < workers {
        copy::<T>(path, job);
        return Ok(());
    }

    call.run_ranked(workers, |rank| {
        if rank < workers {
            let (first, end) = partition_tiles(squares, rank, workers);
            let first = first * SQUARE_ROWS;
            let share = Transposition {
                rows: (first, (end * SQUARE_ROWS).min(features) - first),
                ..*job
            };
            copy::<T>(path, &share);
        }
    })
}

/// Rows a share of the copy is a multiple of: a square of the widest register transpose.
const SQUARE_ROWS: usize = 8;

/// One share of the copy, by the path's vector kernel or element by element.
fn copy<T: GemmElement>(path: T::Path, job: &Transposition<T>) {
    // SAFETY: the job names a finished scratch product, its bias and the output elements
    // of its rows, which this share alone writes.
    if unsafe { T::whole(path, Step::Transpose(job)) } {
        return;
    }

    let (first, count) = job.rows;
    for row in first..first + count {
        for column in 0..job.columns {
            // SAFETY: the element, its bias and its output slot are inside the job.
            unsafe {
                let value = job
                    .from
                    .byte_offset(row as isize * job.from_row)
                    .add(column)
                    .read();
                let value = if job.bias.is_null() {
                    value
                } else {
                    value + job.bias.add(row).read()
                };
                job.to
                    .byte_offset(column as isize * job.to_column)
                    .add(row)
                    .write(value);
            }
        }
    }
}
