//! F64 scalar kernel and walker of the truncating `fmod`. Total: a zero divisor gives
//! NaN, as `fmod(x, 0)` does.

use crate::dtype::F64_DTYPE;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelConfiguration,
    KernelInput, KernelOutcome, KernelOutput, KernelSignature, partition_contiguous,
};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::broadcast::broadcast_output_equals;
use crate::ops::shared::cpu::{
    Offsets, StridedAxes, advance_offsets, direct_serial, elementwise_configs, fill_input_strides,
    packed_elementwise,
};
use crate::ops::shared::simd::PackedRange;
use crate::runtime::CPU_DEVICE;

/// CPU scalar kernel for [`crate::ops::fmod::Fmod`] on `F64`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodF64CpuScalarKernel;

/// Whether a signature is an `F64` broadcast fmod into a fresh packed output.
pub(in crate::ops::fmod) fn supports_f64(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    inputs.len() == 2
        && outputs.len() == 1
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == F64_DTYPE.identity() && spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == F64_DTYPE.element_stride()
        && broadcast_output_equals(inputs[0].shape(), inputs[1].shape(), outputs[0].shape())
}

// SAFETY: F64 CPU only; supports admits matching broadcast signatures; fresh outputs are fully
// initialized; empty layouts neither read nor write.
unsafe impl Kernel for FmodF64CpuScalarKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        supports_f64(signature)
    }

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let signature = query.signature();
        if packed_elementwise(
            signature.inputs[0].layout,
            signature.inputs[1].layout,
            signature.outputs[0].layout,
        ) {
            elementwise_configs(query, IsaLane::Scalar)
        } else {
            direct_serial(query, IsaLane::Scalar)
        }
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let left = call.inputs()[0];
        let right = call.inputs()[1];
        let packed = packed_elementwise(
            left.spec().layout,
            right.spec().layout,
            call.outputs()[0].spec().layout,
        );
        let workers = call
            .configuration()
            .unwrap_or(KernelConfiguration::OPAQUE)
            .workers()
            .max(1) as usize;

        if packed && workers > 1 {
            let numel = call.outputs()[0].spec().layout.numel();
            let span =
                PackedRange::<f64>::from_inputs([left, right], &mut call.outputs()[0], (0, numel));

            call.run_ranked(workers, |rank| {
                if rank >= workers {
                    return;
                }

                let part = partition_contiguous(numel, rank, workers);
                let mut span = span;
                span.start = part.0;
                span.end = part.1;

                // SAFETY: the partition is a disjoint packed F64 span of initialized inputs and
                // exclusive output bytes; view offsets may be unaligned.
                unsafe { fmod_span(span) };
            })?;

            return Ok(KernelOutcome::Ready);
        }

        fmod_cpu_f64(left, right, &mut call.outputs()[0]);
        Ok(KernelOutcome::Ready)
    }
}

/// The native truncating fmod of each element of `span`.
///
/// # Safety
/// `span` covers initialized `F64` inputs and exclusive output slots for `start..end`; view
/// offsets may be unaligned.
#[inline(always)]
pub(in crate::ops::fmod) unsafe fn fmod_span(span: PackedRange<f64>) {
    for index in span.start..span.end {
        // SAFETY: the span covers initialized F64 bytes and exclusive output slots.
        unsafe {
            span.out.add(index).write_unaligned(
                span.left.add(index).read_unaligned() % span.right.add(index).read_unaligned(),
            );
        }
    }
}

/// The F64 walker: any layout the signature admits, serial.
pub(in crate::ops::fmod) fn fmod_cpu_f64(
    left: KernelInput<'_>,
    right: KernelInput<'_>,
    output: &mut KernelOutput<'_>,
) {
    let left_layout = left.spec().layout;
    let right_layout = right.spec().layout;
    let destination = output.spec().layout;
    let numel = destination.numel();

    if numel == 0 {
        return;
    }

    if packed_elementwise(left_layout, right_layout, destination) {
        let span = PackedRange::<f64>::from_inputs([left, right], output, (0, numel));
        // SAFETY: packed F64 inputs cover `numel` initialized elements; the output is exclusive.
        unsafe { fmod_span(span) };
        return;
    }

    let rank = destination.rank();
    let mut inline_left = [0isize; INLINE_RANK];
    let mut inline_right = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_left, mut heap_right, mut heap_coords);
    let (left_strides, right_strides, coords) = if rank <= INLINE_RANK {
        (
            &mut inline_left[..rank],
            &mut inline_right[..rank],
            &mut inline_coords[..rank],
        )
    } else {
        heap_left = vec![0; rank];
        heap_right = vec![0; rank];
        heap_coords = vec![0; rank];
        (
            &mut heap_left[..],
            &mut heap_right[..],
            &mut heap_coords[..],
        )
    };

    fill_input_strides(left_layout, destination.shape(), left_strides);
    fill_input_strides(right_layout, destination.shape(), right_strides);

    let mut walk = StridedAxes {
        shape: destination.shape(),
        left_strides,
        right_strides,
        out_strides: destination.byte_strides(),
        coords,
    };

    let (left_base, right_base, out_base) = (left.as_ptr(), right.as_ptr(), output.as_mut_ptr());
    let mut offsets = Offsets {
        left: left_layout.byte_offset(),
        right: right_layout.byte_offset(),
        out: destination.byte_offset(),
    };

    for index in 0..numel {
        // SAFETY: the odometer stays on initialized layout-proven scalar byte spans, including
        // unaligned view offsets; the fresh packed output has no aliases.
        unsafe {
            let divisor = right_base.add(offsets.right).cast::<f64>().read_unaligned();
            out_base.add(offsets.out).cast::<f64>().write_unaligned(
                left_base.add(offsets.left).cast::<f64>().read_unaligned() % divisor,
            );
        }

        if index + 1 == numel {
            break;
        }
        advance_offsets(&mut offsets, &mut walk);
    }
}
