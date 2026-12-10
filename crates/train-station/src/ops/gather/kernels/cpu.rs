//! The CPU gather kernel: one pass, one output allocation, typed I32/I64 index loads.

use crate::dtype::{Element, I32_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
    partition_contiguous,
};
use crate::ops::copy::host_width;
use crate::ops::gather::index;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::gather_rows::{GatherRows, RowPointers};
use crate::ops::shared::index_lines::{
    FirstFailure, nonempty_shape, nonempty_strides, selection_configurations,
};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

use crate::ops::gather::{GATHER, fits};

/// Gathers the source along the attribute axis into a fresh packed output.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct GatherCpuKernel;

// SAFETY: `supports` admits a host-width source on cpu, an index on cpu that is
// empty or encoded as I32/I64, and an output of the index's shape packed from
// offset 0 with the source's encoding. The axis is wrapped; nonempty indices
// are no larger than the source off the axis. `run` checks every index against
// the axis extent before the source address is formed, so every read is inside the source span the
// dispatcher realized; each output element is written once by its rank's
// disjoint range. Empty outputs return before index or source addressing.
unsafe impl Kernel for GatherCpuKernel {
    type Attributes = usize;

    fn supports(&self, dim: &usize, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let ([table, index], [output]) = (inputs, outputs) else {
            return false;
        };

        host_width(table.dtype).is_some()
            && output.dtype == table.dtype
            && (index.layout.numel() == 0
                || Some(index.layout.element_stride()) == index::width(index.dtype))
            && [table.device, index.device, output.device]
                .iter()
                .all(|device| *device == CPU_DEVICE)
            && table.layout.element_stride() == output.layout.element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.shape() == index.shape()
            && *dim < nonempty_shape(table.shape()).len()
            && fits(table.shape(), *dim, index.shape())
    }

    fn configurations(&self, _dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let numel = query.signature().outputs[0].layout.numel();
        selection_configurations(query, numel)
    }

    fn run(&self, dim: &usize, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[1].spec().dtype == I32_DTYPE.identity() {
            run::<i32>(dim, call)
        } else {
            run::<i64>(dim, call)
        }
    }
}

#[allow(clippy::redundant_locals)] // keep raw pointer fields in their Send/Sync owner
fn run<I: Element + Into<i64>>(
    dim: &usize,
    mut call: KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let [table, index] = [call.inputs()[0], call.inputs()[1]];
    let numel = call.outputs()[0].spec().layout.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let (table_layout, index_layout) = (table.spec().layout, index.spec().layout);
    let rows = GatherRows {
        operation: "gather",
        shape: nonempty_shape(index_layout.shape()),
        index: (
            nonempty_strides(index_layout.byte_strides()),
            index_layout.byte_offset() as isize,
        ),
        table: (
            nonempty_strides(table_layout.byte_strides()),
            table_layout.byte_offset() as isize,
        ),
        dim: *dim,
        bound: nonempty_shape(table_layout.shape())[*dim],
        width: table_layout.element_stride(),
    };

    let pointers = RowPointers {
        index: index.as_ptr(),
        table: table.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
    };

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);
    let first = FirstFailure::new();

    call.run_ranked(workers, |rank| {
        let pointers = pointers;
        if rank >= workers {
            return;
        }

        let range = partition_contiguous(numel, rank, workers);
        if range.0 < range.1 {
            // SAFETY: `supports` fixed the geometry; the dispatcher realized
            // both inputs and owns the output exclusively until the join.
            unsafe { index::copy::<I>(&rows, pointers, (range.0, range.1, &first)) };
        }
    })?;

    if let Some(position) = first.get() {
        // SAFETY: `position` is a recorded failing output position.
        return Err(unsafe { index::failure::<I>(&rows, pointers.index, position) });
    }

    Ok(KernelOutcome::Ready)
}

pub(in crate::ops::gather) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        GATHER,
        ("gather_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        GatherCpuKernel,
    )
}
