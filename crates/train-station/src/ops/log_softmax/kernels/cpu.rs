//! `(x - max) - log(sum exp(x - max))` from one canonical max-sum.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, partition_contiguous};
use crate::ops::shared::axis_rows::{along, read_f32, reduced_axis, row_origin, write_f32};
use crate::ops::shared::canonical::maxsum::{canonical_max_sum, packed_max_sum};
use crate::ops::shared::simd::Isa;

crate::unary_attr_kernels_with!(
    i64,
    run_log_softmax,
    crate::ops::softmax::kernels::dtyped::supports,
    LogSoftmaxCpuScalarKernel,
    LogSoftmaxCpuSseKernel,
    LogSoftmaxCpuAvx2Kernel,
    LogSoftmaxCpuAvx512Kernel
);

pub(in crate::ops::log_softmax) fn run_log_softmax(
    dim: &i64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[0].spec().dtype != crate::F32_DTYPE.identity() {
        return crate::ops::softmax::kernels::dtyped::run::<true>(dim, isa, call);
    }

    let input = call.inputs()[0];
    let source_layout = input.spec().layout;

    if source_layout.numel() == 0 && call.outputs().len() == 1 {
        return Ok(KernelOutcome::Ready);
    }

    let axis = reduced_axis(source_layout.shape(), *dim as isize)?;

    if axis.rows == 0 || (call.outputs().len() == 1 && call.outputs()[0].spec().layout.numel() == 0)
    {
        return Ok(KernelOutcome::Ready);
    }

    let pointers = Pair {
        source: input.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
        statistics: call.outputs().get_mut(1).map(|output| output.as_mut_ptr()),
    };

    let shape = source_layout.shape();
    let source_strides = source_layout.byte_strides();
    let source_base = source_layout.byte_offset();
    let destination_strides = call.outputs()[0].spec().layout.byte_strides();

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers().max(1) as usize)
        .unwrap_or(1);

    let rows = axis.rows;
    let axis_index = axis.axis;
    let extent = axis.extent;

    call.run_ranked(workers, move |rank| {
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(rows, rank, workers);

        for row in start..end {
            log_softmax_row(
                shape,
                pointers,
                source_strides,
                source_base,
                destination_strides,
                axis_index,
                extent,
                row,
                isa,
            );
        }
    })?;

    Ok(KernelOutcome::Ready)
}

#[derive(Clone, Copy)]
struct Pair {
    source: *const u8,
    destination: *mut u8,
    statistics: Option<*mut u8>,
}

// SAFETY: the launch joins before return, and each rank writes disjoint rows.
unsafe impl Send for Pair {}
// SAFETY: workers read the input and write disjoint output rows.
unsafe impl Sync for Pair {}

#[allow(clippy::too_many_arguments)]
fn log_softmax_row(
    shape: &[usize],
    pointers: Pair,
    source_strides: &[isize],
    source_base: usize,
    destination_strides: &[isize],
    axis: usize,
    extent: usize,
    row: usize,
    isa: Option<Isa>,
) {
    let source_origin = row_origin(shape, source_strides, source_base, axis, row);
    let destination_origin = row_origin(shape, destination_strides, 0, axis, row);
    let source_stride = source_strides.get(axis).copied().unwrap_or(0);
    let destination_stride = destination_strides.get(axis).copied().unwrap_or(0);
    let packed = extent != 0 && source_stride == 4 && destination_stride == 4;

    let stats = if packed {
        // SAFETY: the row is an initialized packed F32 span and supports gates the ISA.
        unsafe { packed_max_sum(pointers.source.add(source_origin).cast(), extent, isa) }
    } else {
        canonical_max_sum(extent, |index| {
            read_f32(pointers.source, along(source_origin, source_stride, index))
        })
    };

    // A finite maximum gives `1 <= sum <= n`; any other row is NaN throughout.
    let finite = stats.max.is_finite();
    let shift = stats.sum.ln();

    if let Some(statistics) = pointers.statistics {
        write_f32(statistics, row * 8, stats.max);
        write_f32(statistics, row * 8 + 4, shift);
    }

    if packed {
        // SAFETY: row binding proves disjoint initialized source and exclusive destination
        // spans, including their offsets; kernel supports gates the selected ISA.
        unsafe {
            crate::ops::softmax::row::normalize::<true>(
                isa,
                (
                    pointers.source.add(source_origin).cast(),
                    pointers.destination.add(destination_origin).cast(),
                ),
                extent,
                stats,
                shift,
            );
        }

        return;
    }

    for index in 0..extent {
        let value = read_f32(pointers.source, along(source_origin, source_stride, index));
        let result = if finite {
            value - stats.max - shift
        } else {
            f32::NAN
        };
        write_f32(
            pointers.destination,
            along(destination_origin, destination_stride, index),
            result,
        );
    }
}
