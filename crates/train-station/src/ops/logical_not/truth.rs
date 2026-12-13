//! Fused truth loads shared by the logical operations. Integer widths share one body;
//! floating formats mask only component sign bits so signed zero is false and NaN is true.

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec, partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, OperationIdentity, TensorSpec};
use crate::ops::shared::broadcast::{broadcast_output_equals, infer_broadcast};
use crate::ops::shared::complex;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::predicate::{infer_logical_binary, infer_logical_not};
use crate::ops::shared::small::Small;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

pub(crate) const AND: u8 = 0;
pub(crate) const OR: u8 = 1;
pub(crate) const NOT: u8 = 2;

fn format(dtype: DtypeIdentity) -> Option<(usize, u128)> {
    if let Some(lane) = IntLane::of(dtype) {
        return Some((lane.bytes(), u128::MAX));
    }

    Some(
        if dtype == F16_DTYPE.identity() || dtype == BF16_DTYPE.identity() {
            (2, 0x7fff)
        } else if dtype == F32_DTYPE.identity() {
            (4, 0x7fff_ffff)
        } else if dtype == F64_DTYPE.identity() {
            (8, 0x7fff_ffff_ffff_ffff)
        } else if dtype == C64_DTYPE.identity() {
            (8, 0x7fff_ffff_7fff_ffff)
        } else if dtype == C128_DTYPE.identity() {
            (16, 0x7fff_ffff_ffff_ffff_7fff_ffff_ffff_ffff)
        } else {
            return None;
        },
    )
}

pub(crate) fn infer<const OP: u8>(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    // Preserve the existing Bool inference and its boundary errors.
    if inputs
        .iter()
        .all(|input| input.dtype == BOOL_DTYPE.identity())
    {
        return if OP == NOT {
            infer_logical_not(inputs)
        } else {
            infer_logical_binary(inputs)
        };
    }

    if inputs.len() != if OP == NOT { 1 } else { 2 } {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "logical input arity mismatch",
        ));
    }
    if inputs.iter().any(|input| format(input.dtype).is_none()) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "logical requires a float, complex, bool, or integer dtype",
        ));
    }
    if inputs.iter().any(|input| input.device != CPU_DEVICE) {
        return Err(TensorError::new(ErrorKind::Device, "logical requires cpu"));
    }

    let layout = if OP == NOT {
        Layout::from_shape(inputs[0].shape(), 1)?
    } else {
        infer_broadcast(inputs[0].shape(), inputs[1].shape(), 1)?
    };
    Ok(InferredOutputs::one(TensorSpec::new(
        BOOL_DTYPE.identity(),
        layout,
        CPU_DEVICE,
    )))
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct TruthKernel<const OP: u8>;

// SAFETY: eligibility proves native-width immutable inputs and a fresh packed Bool output.
// Each worker writes its own range, and run_ranked joins before publication.
unsafe impl<const OP: u8> Kernel for TruthKernel<OP> {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        let ([output], inputs) = (signature.outputs, signature.inputs) else {
            return false;
        };
        inputs.len() == if OP == NOT { 1 } else { 2 }
            && inputs
                .iter()
                .any(|input| input.dtype != BOOL_DTYPE.identity())
            && inputs.iter().all(|input| {
                input.device == CPU_DEVICE
                    && format(input.dtype)
                        .is_some_and(|(width, _)| input.layout.element_stride() == width)
            })
            && output.dtype == BOOL_DTYPE.identity()
            && output.device == CPU_DEVICE
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.layout.element_stride() == 1
            && if OP == NOT {
                inputs[0].shape() == output.shape()
            } else {
                broadcast_output_equals(inputs[0].shape(), inputs[1].shape(), output.shape())
            }
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        complex::configurations(query, 0)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        match call.inputs()[0].spec().layout.element_stride() {
            1 => run_right::<u8, OP>(&mut call)?,
            2 => run_right::<u16, OP>(&mut call)?,
            4 => run_right::<u32, OP>(&mut call)?,
            8 => run_right::<u64, OP>(&mut call)?,
            _ => run_right::<u128, OP>(&mut call)?,
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install<const OP: u8>(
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
        TruthKernel::<OP>,
    )
}

trait Bits: Copy {
    fn nonzero(self, mask: u128) -> bool;
}

macro_rules! truth_bits {
    ($($element:ty),* $(,)?) => {$(
        impl Bits for $element {
            #[inline(always)]
            fn nonzero(self, mask: u128) -> bool {
                self & mask as Self != 0
            }
        }
    )*};
}
truth_bits!(u8, u16, u32, u64, u128);

fn run_right<Left: Bits, const OP: u8>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if OP == NOT {
        return run_of::<Left, Left, OP>(call);
    }
    match call.inputs()[1].spec().layout.element_stride() {
        1 => run_of::<Left, u8, OP>(call),
        2 => run_of::<Left, u16, OP>(call),
        4 => run_of::<Left, u32, OP>(call),
        8 => run_of::<Left, u64, OP>(call),
        _ => run_of::<Left, u128, OP>(call),
    }
}

struct Job<'a> {
    inputs: [*const u8; 2],
    output: *mut u8,
    channels: Channels<'a, 2>,
    masks: [u128; 2],
    numel: usize,
    packed: bool,
}

// SAFETY: input leases remain immutable until every rank joins.
unsafe impl Send for Job<'_> {}
// SAFETY: workers write disjoint packed output ranges and only read inputs and metadata.
unsafe impl Sync for Job<'_> {}

fn run_of<Left: Bits, Right: Bits, const OP: u8>(
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let layout = call.outputs()[0].spec().layout;
    let numel = layout.numel();

    if numel == 0 {
        return Ok(());
    }

    let inputs = [
        call.inputs()[0],
        call.inputs()[if OP == NOT { 0 } else { 1 }],
    ];
    let mut strides: [Small<isize, 8>; 2] =
        std::array::from_fn(|_| Small::filled(layout.rank(), 0));

    for (input, strides) in inputs.iter().zip(&mut strides) {
        fill_input_strides(input.spec().layout, layout.shape(), strides.as_mut_slice());
    }

    let job = Job {
        inputs: inputs.map(|input| input.as_ptr()),
        output: call.outputs()[0].as_mut_ptr(),
        channels: Channels {
            shape: layout.shape(),
            strides: std::array::from_fn(|index| strides[index].as_slice()),
            bases: inputs.map(|input| input.spec().layout.byte_offset() as isize),
        },
        masks: inputs.map(|input| format(input.spec().dtype).unwrap().1),
        numel,
        packed: inputs.iter().all(|input| {
            input.spec().layout.is_contiguous() && input.spec().shape() == layout.shape()
        }),
    };
    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        run_range::<Left, Right, OP>(&job, partition_contiguous(job.numel, rank, workers));
    })?;

    Ok(())
}

fn run_range<Left: Bits, Right: Bits, const OP: u8>(job: &Job<'_>, range: (usize, usize)) {
    let (mut start, end) = range;

    if start == end {
        return;
    }
    let mut cursor = Segments::at(job.channels, start);
    let widths = [size_of::<Left>() as isize, size_of::<Right>() as isize];

    while start < end {
        let (offsets, count, steps) = if job.packed {
            (
                std::array::from_fn(|index| {
                    job.channels.bases[index] + start as isize * widths[index]
                }),
                end - start,
                widths,
            )
        } else {
            let run = cursor.next(end - start);
            (run.offsets, run.len, cursor.steps())
        };

        for lane in 0..count {
            // SAFETY: eligibility and the broadcast walk prove both native-width reads;
            // this rank exclusively owns the output range, including its tail.
            unsafe {
                let left = job.inputs[0]
                    .offset(offsets[0] + lane as isize * steps[0])
                    .cast::<Left>()
                    .read_unaligned()
                    .nonzero(job.masks[0]);

                let result = if OP == NOT {
                    !left
                } else {
                    let right = job.inputs[1]
                        .offset(offsets[1] + lane as isize * steps[1])
                        .cast::<Right>()
                        .read_unaligned()
                        .nonzero(job.masks[1]);
                    if OP == AND {
                        left & right
                    } else {
                        left | right
                    }
                };
                job.output.add(start + lane).write(u8::from(result));
            }
        }

        start += count;
    }
}
