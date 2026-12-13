//! Coarse dtype dispatch and disjoint-row binding for F64/F16/BF16 forward kernels.

use crate::TensorError;
use crate::dtype::{Bf16, F16, F64_DTYPE};
use crate::kernel::{KernelCall, KernelOutcome, KernelSignature, partition_contiguous};
use crate::ops::{
    shared::axis_rows::{reduced_axis, row_origin},
    shared::predicate::{supports_unary_f64, supports_unary_half},
    shared::simd::Isa,
};
use crate::tensor::Layout;

use super::float::RowStorage;

pub(crate) fn supports(signature: KernelSignature<'_>) -> bool {
    supports_unary_f64(signature) || supports_unary_half(signature)
}

pub(crate) fn run<const LOG: bool>(
    dim: &i64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if dtype == F64_DTYPE.identity() {
        forward::<f64, LOG>(*dim, isa, call)
    } else if dtype == crate::F16_DTYPE.identity() {
        forward::<F16, LOG>(*dim, isa, call)
    } else {
        forward::<Bf16, LOG>(*dim, isa, call)
    }
}

fn forward<S: RowStorage, const LOG: bool>(
    dim: i64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let source_layout = input.spec().layout;

    if source_layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let axis = reduced_axis(source_layout.shape(), dim as isize)?;
    let work = Rows {
        source: input.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
        source_layout,
        destination_layout: call.outputs()[0].spec().layout,
        axis: axis.axis,
        extent: axis.extent,
    };

    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        let (start, end) = partition_contiguous(axis.rows, rank, workers);
        for row in start..end {
            work.run::<S, LOG>(row, isa);
        }
    })?;
    Ok(KernelOutcome::Ready)
}

struct Rows<'a> {
    source: *const u8,
    destination: *mut u8,
    source_layout: &'a Layout,
    destination_layout: &'a Layout,
    axis: usize,
    extent: usize,
}

// SAFETY: run_ranked joins before return, retaining both layouts and storage leases.
unsafe impl Send for Rows<'_> {}
// SAFETY: source reads are immutable and ranks own disjoint logical destination rows.
unsafe impl Sync for Rows<'_> {}

impl Rows<'_> {
    fn run<S: RowStorage, const LOG: bool>(&self, row: usize, isa: Option<Isa>) {
        let shape = self.source_layout.shape();
        let source_strides = self.source_layout.byte_strides();
        let destination_strides = self.destination_layout.byte_strides();
        let source_origin = row_origin(
            shape,
            source_strides,
            self.source_layout.byte_offset(),
            self.axis,
            row,
        );
        let destination_origin = row_origin(shape, destination_strides, 0, self.axis, row);
        let strides = (
            source_strides.get(self.axis).copied().unwrap_or(0),
            destination_strides.get(self.axis).copied().unwrap_or(0),
        );

        // SAFETY: inference and supports prove both layouts; row partitioning provides
        // exclusive output spans and the selected kernel gates the ISA.
        unsafe {
            super::typed_row::run::<S, LOG>(
                isa,
                (
                    self.source.add(source_origin),
                    self.destination.add(destination_origin),
                ),
                strides,
                self.extent,
            );
        }
    }
}
