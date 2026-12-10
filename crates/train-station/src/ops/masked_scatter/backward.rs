//! The masked_scatter adjoints.

use crate::ErrorKind;
use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, LiveSpan, elementwise_candidates, partition_contiguous,
};
use crate::ops::masked_select::Discovery;
use crate::ops::masked_select::kernels::cpu::{Geometry, Operands, compact_blocks_with_features};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, bind_and_run, checkout_dense, elementwise_force, prefer_schedule,
    publish_checked, zero_dense,
};
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{FirstFailure, nonempty_shape, nonempty_strides};
use crate::ops::shared::small::Small;
use crate::tensor::Tensor;

/// The cotangent with the true positions zeroed: the target kept nothing there.
pub(super) fn target_gradient(seed: &Tensor, mask: &Tensor) -> Result<Tensor, TensorError> {
    super::zero_selected(seed, mask)
}

/// The gradient of input `ordinal` (the target, or else the source): shared by the
/// legacy and the requested derivative. `source_shape` is read only for the source.
pub(super) fn gradient<'a>(
    operands: (&Discovery, &Tensor, &Tensor),
    ordinal: usize,
    source_shape: impl FnOnce() -> Result<&'a [usize], TensorError>,
) -> Result<Tensor, TensorError> {
    let (discovery, cotangent, mask) = operands;
    if ordinal == 0 {
        target_gradient(cotangent, mask)
    } else {
        source_gradient(discovery, (cotangent, mask), source_shape()?)
    }
}

/// The cotangent of the true positions in row-major order, packed into the
/// source's shape, then `+0` for the source elements the mask did not consume.
///
/// The compaction is `masked_select`'s over the saved block table, so nothing
/// is counted again; the tail is zeroed by the same launch.
#[allow(clippy::redundant_locals)] // the copy keeps the closure from capturing the raw pointers
pub(super) fn source_gradient(
    discovery: &Discovery,
    operands: (&Tensor, &Tensor),
    source_shape: &[usize],
) -> Result<Tensor, TensorError> {
    let (cotangent, mask) = operands;
    let Discovery::Resolved { count, blocks } = discovery else {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "masked_scatter_ was never discovered",
        ));
    };

    let count = *count;
    let runtime = cotangent.value().runtime();
    let mut checked = checkout_dense(runtime, source_shape, cotangent.value().dtype())?;
    let width = checked.layout.element_stride();
    let output_bytes = checked.allocation.as_mut_ptr();
    let numel = checked.layout.numel();

    if count == 0 {
        zero_dense(output_bytes, numel * width);
        return Ok(publish_checked(runtime, checked));
    }

    let shape = cotangent.shape();
    let mut mask_strides = Small::<isize, INLINE_RANK>::filled(shape.len(), 0);
    fill_input_strides(mask.layout(), shape, mask_strides.as_mut_slice());
    let cotangent_lease = Value::realize(cotangent.value())?;
    let mask_lease = Value::realize(mask.value())?;

    let geometry = Geometry {
        shape: nonempty_shape(shape),
        strides: [
            nonempty_strides(mask_strides.as_slice()),
            nonempty_strides(cotangent.layout().byte_strides()),
        ],
        bases: [
            mask.layout().byte_offset() as isize,
            cotangent.layout().byte_offset() as isize,
        ],
        positions: cotangent.numel(),
        counts: blocks.as_slice(),
    };

    let operands = Operands {
        mask: mask_lease.as_ptr(),
        source: cotangent_lease.as_ptr(),
        output: output_bytes,
        width,
    };

    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;
    let issued = (cotangent.numel() as u64).saturating_mul(1 + 2 * width as u64);

    let list = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel: cotangent.numel(),
        worker_limit: limit.min(geometry.counts.len().clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 1,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: issued,
        dtype_bytes: width as u16,
        proposal: Proposal::SEED,
    });

    let candidates = list.as_slice();
    let first = FirstFailure::new();
    let features = runtime.cpu_features();

    bind_and_run(
        ScheduleBind {
            runtime,
            preferred: prefer_schedule(candidates),
            candidates,
            forced: elementwise_force(runtime),
            kernel_name: "masked_scatter_adjoint_cpu",
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;

            grant.exact_team(grant.client(), workers)?.run(|rank| {
                let operands = operands;
                if rank >= workers {
                    return;
                }

                let tail = partition_contiguous(numel - count, rank, workers);
                // SAFETY: the checkout holds `numel` encodings; tails are disjoint and
                // lie after the `count` compacted slots.
                zero_dense(
                    unsafe { operands.output.add((count + tail.0) * width) },
                    (tail.1 - tail.0) * width,
                );

                let range = partition_contiguous(geometry.counts.len(), rank, workers);
                if range.0 < range.1 {
                    // SAFETY: the saved table sums to `count`, which fits the
                    // output; the strides address the realized mask and cotangent.
                    unsafe {
                        compact_blocks_with_features(&geometry, (operands, range, &first), features)
                    };
                }
            })?;

            match first.get() {
                Some(_) => Err(TensorError::new(
                    ErrorKind::Execution,
                    "masked_scatter_ mask changed after its count was taken",
                )),
                None => Ok(()),
            }
        },
    )?;

    drop(mask_lease);
    drop(cotangent_lease);
    Ok(publish_checked(runtime, checked))
}
