//! `isnan`, `isinf` and `isfinite` for the dtypes the F32 and integer classify kernels do not
//! cover: F64, F16, BF16, C64 and C128. A Bool per element; a complex element is NaN or infinite
//! when either component is (ATen's `isnan`/`isinf`), finite when both are.

use super::complex;
use super::cpu::fill_input_strides;
use super::index_lines::{Channels, Segments};
use super::small::Small;
use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, DtypeIdentity, F16, F16_DTYPE,
    F64_DTYPE,
};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec, partition_contiguous,
};
use crate::operation::OperationIdentity;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

/// Which classification a kernel computes.
pub(crate) const NAN: u8 = 0;
pub(crate) const INFINITE: u8 = 1;
pub(crate) const FINITE: u8 = 2;

/// An element whose class is read from its components: `(some component NaN, some infinite)`.
trait Marked: Copy {
    fn marks(self) -> (bool, bool);
}

impl Marked for f64 {
    #[inline(always)]
    fn marks(self) -> (bool, bool) {
        (self.is_nan(), self.is_infinite())
    }
}
// The two-byte formats decode exactly to binary32, keeping NaN and infinity.
impl Marked for F16 {
    #[inline(always)]
    fn marks(self) -> (bool, bool) {
        let value = self.to_f32();
        (value.is_nan(), value.is_infinite())
    }
}

impl Marked for Bf16 {
    #[inline(always)]
    fn marks(self) -> (bool, bool) {
        let value = self.to_f32();
        (value.is_nan(), value.is_infinite())
    }
}

impl Marked for C64 {
    #[inline(always)]
    fn marks(self) -> (bool, bool) {
        (
            self.re.is_nan() | self.im.is_nan(),
            self.re.is_infinite() | self.im.is_infinite(),
        )
    }
}

impl Marked for C128 {
    #[inline(always)]
    fn marks(self) -> (bool, bool) {
        (
            self.re.is_nan() | self.im.is_nan(),
            self.re.is_infinite() | self.im.is_infinite(),
        )
    }
}

#[inline(always)]
fn class_of<T: Marked, const KIND: u8>(value: T) -> bool {
    let (nan, infinite) = value.marks();
    match KIND {
        NAN => nan,
        INFINITE => infinite,
        _ => !(nan | infinite),
    }
}

/// The classification `KIND` over real (`COMPLEX` false) or complex elements.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct WideClass<const KIND: u8, const COMPLEX: bool>;

/// Dtypes of the real kernel; the complex kernel takes C64 and C128.
pub(crate) fn is_real_wide(dtype: DtypeIdentity) -> bool {
    dtype == F64_DTYPE.identity() || dtype == F16_DTYPE.identity() || dtype == BF16_DTYPE.identity()
}

/// One admitted input of this kernel's element class and a fresh packed Bool output of its shape.
fn supports<const COMPLEX: bool>(signature: KernelSignature<'_>) -> bool {
    let ([output], [input]) = (signature.outputs, signature.inputs) else {
        return false;
    };
    let admitted = if COMPLEX {
        complex::dtype(input.dtype).is_some()
    } else {
        is_real_wide(input.dtype)
    };

    admitted
        && input.device == CPU_DEVICE
        && output.dtype == BOOL_DTYPE.identity()
        && output.device == CPU_DEVICE
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.layout.element_stride() == BOOL_DTYPE.element_stride()
        && input.shape() == output.shape()
}

// SAFETY: `supports` admits one native input of the element class and an exclusive packed Bool
// output of its shape; ranked writes are disjoint and every rank joins before return.
unsafe impl<const KIND: u8, const COMPLEX: bool> Kernel for WideClass<KIND, COMPLEX> {
    type Attributes = ();
    const DOMAIN: crate::kernel::KernelDomain = if COMPLEX {
        crate::kernel::KernelDomain::Complex
    } else {
        crate::kernel::KernelDomain::Any
    };

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        supports::<COMPLEX>(signature)
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        complex::configurations(query, 1)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let dtype = call.inputs()[0].spec().dtype;
        if dtype == F64_DTYPE.identity() {
            run_of::<f64, KIND>(&mut call)?;
        } else if dtype == F16_DTYPE.identity() {
            run_of::<F16, KIND>(&mut call)?;
        } else if dtype == BF16_DTYPE.identity() {
            run_of::<Bf16, KIND>(&mut call)?;
        } else if dtype == C64_DTYPE.identity() {
            run_of::<C64, KIND>(&mut call)?;
        } else {
            debug_assert!(dtype == C128_DTYPE.identity());
            run_of::<C128, KIND>(&mut call)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

struct Job<'a> {
    input: *const u8,
    output: *mut u8,
    channels: Channels<'a, 1>,
    numel: usize,
    packed: bool,
}

// SAFETY: the input lease is immutable until joined completion.
unsafe impl Send for Job<'_> {}
// SAFETY: each rank owns disjoint output elements.
unsafe impl Sync for Job<'_> {}

fn run_of<T: Marked, const KIND: u8>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let layout = call.outputs()[0].spec().layout;
    let numel = layout.numel();

    if numel == 0 {
        return Ok(());
    }

    let width = size_of::<T>();
    let input = &call.inputs()[0];
    let input_layout = input.spec().layout;
    let packed = input_layout.is_contiguous();
    let mut strides = Small::<isize, 8>::filled(layout.rank(), 0);
    fill_input_strides(input_layout, layout.shape(), strides.as_mut_slice());

    let job = Job {
        input: input.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        channels: Channels {
            shape: layout.shape(),
            strides: [strides.as_slice()],
            bases: [input_layout.byte_offset() as isize],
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
            let (offset, count, step) = if job.packed {
                (
                    job.channels.bases[0] + (start * width) as isize,
                    end - start,
                    width as isize,
                )
            } else {
                let run = cursor.next(end - start);
                (run.offsets[0], run.len, steps[0])
            };

            for lane in 0..count {
                // SAFETY: the walk addresses initialized native elements of this dtype and this
                // rank owns output elements start..end.
                unsafe {
                    let value = job
                        .input
                        .offset(offset + lane as isize * step)
                        .cast::<T>()
                        .read_unaligned();
                    job.output
                        .add(start + lane)
                        .write(u8::from(class_of::<T, KIND>(value)));
                }
            }
            start += count;
        }
    })?;

    Ok(())
}

/// Registers the real and complex kernels of classification `KIND` for `operation`.
pub(crate) fn install<const KIND: u8>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    names: (&'static str, &'static str),
) -> Result<(), TensorError> {
    let provider = ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0");
    builder.register_kernel(
        KernelSpec {
            operation,
            identity: KernelIdentity {
                name: names.0,
                version: "1.0.0",
            },
            priority: 900,
            provider,
        },
        WideClass::<KIND, false>,
    )?;
    builder.register_kernel(
        KernelSpec {
            operation,
            identity: KernelIdentity {
                name: names.1,
                version: "1.0.0",
            },
            priority: 901,
            provider,
        },
        WideClass::<KIND, true>,
    )
}
