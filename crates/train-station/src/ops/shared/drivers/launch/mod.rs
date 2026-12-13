//! KernelCall launch borrowing the driver-classified span for this invocation.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, KernelConfiguration, KernelOutcome, partition_contiguous};
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::drivers::ranked_layout;
use crate::ops::shared::lane_ops::LaneElement;

use super::live::{LiveDispatch, LiveJob, drive_binary, drive_unary};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::x86::{run_live_binary, run_live_unary};

pub(crate) fn note_fail(slot: &AtomicUsize, absolute: usize) {
    let mut cur = slot.load(Ordering::Relaxed);
    while absolute < cur {
        match slot.compare_exchange_weak(cur, absolute, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

pub(crate) fn indexed_failure(label: &'static str, index: usize) -> TensorError {
    TensorError::new(ErrorKind::Execution, format!("{label} at index {index}"))
}

#[derive(Clone, Copy)]
struct LivePtrs {
    inputs: [*const u8; 2],
    output: *mut u8,
}

// SAFETY: the owner joins before any worker returns, and each rank writes a disjoint output range.
unsafe impl Send for LivePtrs {}
// SAFETY: workers only read the two inputs and write disjoint output ranges.
unsafe impl Sync for LivePtrs {}

#[allow(clippy::redundant_locals)]
pub(crate) fn run_binary_live<B: BinaryBody, E: LaneElement>(
    body: B,
    call: &mut KernelCall<'_>,
    dispatch: LiveDispatch<'_>,
) -> Result<KernelOutcome, TensorError> {
    let plan = dispatch.plan;
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let numel = call.outputs()[0].spec().layout.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;

    let ptrs = LivePtrs {
        inputs: [left.as_ptr(), right.as_ptr()],
        output: call.outputs()[0].as_mut_ptr(),
    };

    call.run_ranked(
        workers,
        ranked_layout(|rank| {
            let ptrs = ptrs;
            if rank >= workers {
                return;
            }

            let (start, end) = partition_contiguous(numel, rank, workers);
            if start >= end {
                return;
            }

            let job = LiveJob {
                plan,
                inputs: ptrs.inputs,
                output: ptrs.output,
                start,
                end,
            };

            // SAFETY: workers join before these pointers drop. For a fresh packed
            // output, logical index i writes base + i * element width, so the
            // disjoint partitions stay disjoint even when a cut is inside a row.
            // Signed/zero input steps only share immutable initialized bytes.
            unsafe {
                match dispatch.isa {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    Some(isa) => run_live_binary::<B, E>(body, isa, plan.class, job),
                    _ => drive_binary::<B, E::Scalar>(body, &job),
                }
            };
        }),
    )?;

    Ok(KernelOutcome::Ready)
}

#[allow(clippy::redundant_locals)]
pub(crate) fn run_unary_live<B: UnaryBody, E: LaneElement>(
    body: B,
    call: &mut KernelCall<'_>,
    dispatch: LiveDispatch<'_>,
) -> Result<KernelOutcome, TensorError> {
    let plan = dispatch.plan;
    let input = call.inputs()[0];
    let numel = call.outputs()[0].spec().layout.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;

    let ptrs = LivePtrs {
        inputs: [input.as_ptr(), input.as_ptr()],
        output: call.outputs()[0].as_mut_ptr(),
    };

    call.run_ranked(
        workers,
        ranked_layout(|rank| {
            let ptrs = ptrs;
            if rank >= workers {
                return;
            }

            let (start, end) = partition_contiguous(numel, rank, workers);
            if start >= end {
                return;
            }

            let job = LiveJob {
                plan,
                inputs: ptrs.inputs,
                output: ptrs.output,
                start,
                end,
            };

            // SAFETY: workers join before these pointers drop, and ranks write disjoint ranges.
            unsafe {
                match dispatch.isa {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    Some(isa) => run_live_unary::<B, E>(body, isa, plan.class, job),
                    _ => drive_unary::<B, E::Scalar>(body, &job),
                }
            };
        }),
    )?;

    Ok(KernelOutcome::Ready)
}

#[cfg(test)]
mod tests;
