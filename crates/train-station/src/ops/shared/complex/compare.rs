//! Complex `eq` and `ne`: a Bool per broadcast pair, equal when both components compare equal as
//! floats (NaN unequal to everything, `-0 == +0`), as ATen's `c10::complex::operator==`.

use crate::dtype::{BOOL_DTYPE, C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec, partition_contiguous,
};
use crate::operation::OperationIdentity;
use crate::ops::shared::broadcast::broadcast_output_equals;
use crate::ops::shared::complex;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments};
use crate::ops::shared::small::Small;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

/// Complex equality (`NOT_EQUAL` false) or inequality (true) into a packed Bool buffer.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct ComplexCompare<const NOT_EQUAL: bool>;

/// Two complex operands of one dtype on the CPU, a fresh packed Bool output they broadcast to.
fn supports(signature: KernelSignature<'_>) -> bool {
    let ([output], [left, right]) = (signature.outputs, signature.inputs) else {
        return false;
    };
    let Some(dtype) = complex::dtype(left.dtype) else {
        return false;
    };

    right.dtype == left.dtype
        && left.device == CPU_DEVICE
        && right.device == CPU_DEVICE
        && left.layout.element_stride() == dtype.width()
        && right.layout.element_stride() == dtype.width()
        && output.dtype == BOOL_DTYPE.identity()
        && output.device == CPU_DEVICE
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.layout.element_stride() == BOOL_DTYPE.element_stride()
        && broadcast_output_equals(left.shape(), right.shape(), output.shape())
}

// SAFETY: `supports` admits two native complex inputs and an exclusive packed Bool output of the
// broadcast shape; ranked writes are disjoint and every rank joins before return.
unsafe impl<const NOT_EQUAL: bool> Kernel for ComplexCompare<NOT_EQUAL> {
    type Attributes = ();
    const DOMAIN: crate::KernelDomain = crate::KernelDomain::Complex;

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        supports(signature)
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        complex::configurations(query, 2)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
            run_of::<C64, NOT_EQUAL>(&mut call)?;
        } else {
            run_of::<C128, NOT_EQUAL>(&mut call)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

struct Job<'a> {
    inputs: [*const u8; 2],
    output: *mut u8,
    channels: Channels<'a, 2>,
    numel: usize,
    packed: bool,
}

// SAFETY: the input leases are immutable until joined completion.
unsafe impl Send for Job<'_> {}
// SAFETY: each rank owns disjoint output elements.
unsafe impl Sync for Job<'_> {}

fn run_of<C: Complex + PartialEq, const NOT_EQUAL: bool>(
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let layout = call.outputs()[0].spec().layout;
    let numel = layout.numel();
    if numel == 0 {
        return Ok(());
    }

    let width = size_of::<C>();
    let inputs = call.inputs();
    let packed = inputs
        .iter()
        .all(|input| input.spec().layout.is_contiguous() && input.spec().shape() == layout.shape());
    let mut strides: [Small<isize, 8>; 2] =
        std::array::from_fn(|_| Small::filled(layout.rank(), 0));
    let mut bases = [0isize; 2];
    let mut pointers = [std::ptr::null(); 2];
    for (index, input) in inputs.iter().enumerate() {
        fill_input_strides(
            input.spec().layout,
            layout.shape(),
            strides[index].as_mut_slice(),
        );
        bases[index] = input.spec().layout.byte_offset() as isize;
        pointers[index] = input.as_ptr();
    }

    let job = Job {
        inputs: pointers,
        output: call.outputs()[0].as_mut_ptr(),
        channels: Channels {
            shape: layout.shape(),
            strides: std::array::from_fn(|channel| strides[channel].as_slice()),
            bases,
        },
        numel,
        packed,
    };
    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        let job = &job;
        let (mut start, end) = partition_contiguous(job.numel, rank, workers);
        let mut cursor = Segments::at(job.channels, start);
        let steps = cursor.steps();
        while start < end {
            let (offsets, count, steps) = if job.packed {
                (
                    std::array::from_fn(|channel| {
                        job.channels.bases[channel] + (start * width) as isize
                    }),
                    end - start,
                    [width as isize; 2],
                )
            } else {
                let run = cursor.next(end - start);
                (run.offsets, run.len, steps)
            };

            for lane in 0..count {
                // SAFETY: broadcast strides address initialized native complex elements and this
                // rank owns output elements start..end.
                unsafe {
                    let left = job.inputs[0]
                        .offset(offsets[0] + lane as isize * steps[0])
                        .cast::<C>()
                        .read_unaligned();
                    let right = job.inputs[1]
                        .offset(offsets[1] + lane as isize * steps[1])
                        .cast::<C>()
                        .read_unaligned();
                    let equal = left == right;
                    job.output
                        .add(start + lane)
                        .write(u8::from(equal != NOT_EQUAL));
                }
            }
            start += count;
        }
    })?;

    Ok(())
}

/// Registers complex `eq` (`NOT_EQUAL` false) or `ne` (true) as a kernel of `operation`.
pub(crate) fn install<const NOT_EQUAL: bool>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    name: &'static str,
) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation,
            identity: KernelIdentity {
                name,
                version: "1.0.0",
            },
            priority: 900,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ComplexCompare::<NOT_EQUAL>,
    )
}
