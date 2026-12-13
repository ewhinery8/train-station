//! Fused per-axis softmax. One canonical max-sum, then `exp(x - max) / sum`.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, partition_contiguous};
use crate::ops::shared::axis_rows::{along, reduced_axis, row_origin};
use crate::ops::shared::canonical::maxsum::{canonical_max_sum, stored_max_sum};
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::simd::Isa;

#[derive(Clone, Copy)]
struct RowPtrs {
    source: *const u8,
    destination: *mut u8,
}

// SAFETY: the launch joins before return, and each rank writes disjoint rows.
unsafe impl Send for RowPtrs {}
// SAFETY: workers read the input and write disjoint output rows.
unsafe impl Sync for RowPtrs {}

crate::unary_attr_kernels_with!(
    i64,
    run_softmax,
    crate::ops::softmax::kernels::dtyped::supports,
    SoftmaxCpuScalarKernel,
    SoftmaxCpuSseKernel,
    SoftmaxCpuAvx2Kernel,
    SoftmaxCpuAvx512Kernel
);

fn run_softmax(
    dim: &i64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[0].spec().dtype != crate::F32_DTYPE.identity() {
        return crate::ops::softmax::kernels::dtyped::run::<false>(dim, isa, call);
    }

    let input = call.inputs()[0];
    let source_layout = input.spec().layout;
    let numel = call.outputs()[0].spec().layout.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let axis = reduced_axis(source_layout.shape(), *dim as isize)?;
    let pointers = RowPtrs {
        source: input.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
    };

    let source_base = source_layout.byte_offset();
    let shape = source_layout.shape();
    let source_strides = source_layout.byte_strides();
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
            softmax_row(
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

#[allow(clippy::too_many_arguments)]
fn softmax_row(
    shape: &[usize],
    pointers: RowPtrs,
    source_strides: &[isize],
    source_base: usize,
    destination_strides: &[isize],
    axis: usize,
    extent: usize,
    row: usize,
    isa: Option<Isa>,
) {
    let source_ptr = pointers.source;
    let destination_ptr = pointers.destination;
    let source_origin = row_origin(shape, source_strides, source_base, axis, row);
    let destination_origin = row_origin(shape, destination_strides, 0, axis, row);
    let source_stride = source_strides.get(axis).copied().unwrap_or(0);
    let destination_stride = destination_strides.get(axis).copied().unwrap_or(0);

    if source_stride == 4 && destination_stride == 4 {
        // SAFETY: row origins and unit F32 strides prove initialized input and exclusive
        // output spans; kernel supports gates the ISA and the output is fresh.
        unsafe {
            let source = source_ptr.add(source_origin).cast::<f32>();
            let destination = destination_ptr.add(destination_origin).cast::<f32>();
            let (statistics, kept) = stored_max_sum((source, destination), extent, isa);
            if kept {
                crate::ops::softmax::row::scale(isa, (destination, extent), statistics.sum);
            } else {
                crate::ops::softmax::row::normalize::<false>(
                    isa,
                    (source, destination),
                    extent,
                    statistics,
                    0.0,
                );
            }
        }
        return;
    }

    let stats = canonical_max_sum(extent, |index| {
        read_f32(source_ptr, along(source_origin, source_stride, index))
    });

    for index in 0..extent {
        let value = read_f32(source_ptr, along(source_origin, source_stride, index));
        let numerator = exp_f32(value - stats.max);
        write_f32(
            destination_ptr,
            along(destination_origin, destination_stride, index),
            numerator / stats.sum,
        );
    }
}

/// Seeded softmax VJP `y * (gy - sum(gy * y))` with a canonical row sum.
pub(in crate::ops::softmax) fn softmax_vjp(
    seed: &crate::tensor::Tensor,
    output: &crate::tensor::Tensor,
    dim: i64,
) -> Result<crate::tensor::Tensor, TensorError> {
    crate::ops::softmax::backward::vjp::vjp::<false>(seed, output, dim)
}

fn read_f32(source: *const u8, offset: usize) -> f32 {
    // SAFETY: callers pass a logical offset inside a realized f32 tensor.
    unsafe { source.add(offset).cast::<f32>().read() }
}

fn write_f32(destination: *mut u8, offset: usize, value: f32) {
    // SAFETY: callers pass an exclusive offset inside the output lease.
    unsafe { destination.add(offset).cast::<f32>().write(value) }
}

fn exp_f32(value: f32) -> f32 {
    let mut out = 0.0f32;
    // SAFETY: `out` is one exclusive f32 slot.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut out) };
    out
}
