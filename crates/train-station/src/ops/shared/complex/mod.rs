//! Monomorphized complex pointwise bodies over live broadcast strides.

use super::cpu::fill_input_strides;
use super::index_lines::{Channels, Segments};
use super::small::Small;
use crate::dtype::{C64, C64_DTYPE, C128, C128_DTYPE, Complex, Dtype, DtypeIdentity};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers,
    elementwise_candidates, partition_contiguous, signature_access,
};
use crate::operation::OperationIdentity;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
pub(super) mod apply;
pub(crate) mod compare;
pub(crate) mod map;
pub(crate) mod math;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod packed;

#[inline]
pub(crate) fn dtype(identity: DtypeIdentity) -> Option<&'static Dtype> {
    if identity == C64_DTYPE.identity() {
        Some(&C64_DTYPE)
    } else if identity == C128_DTYPE.identity() {
        Some(&C128_DTYPE)
    } else {
        None
    }
}

// add/sub/mul/div/square; conjugated-factor mul/div, square VJP, negate,
// conjugate, right-div VJP; exp, exp2, expm1, log, log2, log10 and log1p (11 to 17); abs (18,
// the one body with a real output); the VJPs of abs, exp2, expm1, log2, log10 and log1p
// (19 to 25, with `log`); the VJPs of sqrt, rsqrt, reciprocal, sin, cos and tan (26 to 31, from
// the saved output of sqrt and tan and the saved input of the others); sqrt, rsqrt, reciprocal,
// sin, cos and tan (32 to 37); the VJPs of asin, acos, atan, sinh, cosh, tanh, asinh, acosh and
// atanh (38 to 46, from the saved input, `tanh` recomputing its output) and the nine functions
// (47 to 55); the sigmoid VJP (56, from the saved input, recomputing its output), `sigmoid` and
// `silu` (57, 58). The map is selected once outside the element loop.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct Pointwise<const OP: u8, const VECTOR: bool = false>;

/// The tag of `abs`, whose output is the real dtype of the complex input.
pub(crate) const ABS: u8 = 18;

/// The number of tensor operands of a body.
pub(crate) const fn operands(op: u8) -> usize {
    match op {
        4 | 8 | 9 | 11..=18 | 32..=37 | 47..=55 | 57 | 58 => 1,
        10 => 3,
        _ => 2,
    }
}

pub(crate) fn supports(signature: KernelSignature<'_>, count: usize) -> bool {
    let ([output], inputs) = (signature.outputs, signature.inputs) else {
        return false;
    };
    inputs.len() == count
        && dtype(output.dtype).is_some_and(|dtype| {
            output.device == CPU_DEVICE
                && output.layout.is_contiguous()
                && output.layout.byte_offset() == 0
                && output.layout.element_stride() == dtype.width()
                && inputs.iter().all(|input| {
                    input.dtype == output.dtype
                        && input.device == CPU_DEVICE
                        && input.layout.element_stride() == dtype.width()
                })
        })
}

/// `abs`: one native complex input and its real counterpart as the packed output.
fn supports_abs(signature: KernelSignature<'_>) -> bool {
    let ([output], [input]) = (signature.outputs, signature.inputs) else {
        return false;
    };
    dtype(input.dtype).is_some_and(|complex| {
        output.dtype == real_counterpart(input.dtype)
            && output.device == CPU_DEVICE
            && input.device == CPU_DEVICE
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.layout.element_stride() == complex.width() / 2
            && input.layout.element_stride() == complex.width()
    })
}

/// The real dtype of a component of the complex dtype `identity`.
pub(crate) fn real_counterpart(identity: DtypeIdentity) -> DtypeIdentity {
    if identity == C64_DTYPE.identity() {
        crate::F32_DTYPE.identity()
    } else {
        crate::F64_DTYPE.identity()
    }
}

pub(crate) fn configurations(query: ConfigurationQuery<'_>, flops: u64) -> ConfigurationSet {
    configurations_of(query, flops, IsaLane::Scalar)
}

fn configurations_of(query: ConfigurationQuery<'_>, flops: u64, isa: IsaLane) -> ConfigurationSet {
    let signature = query.signature();
    let out = signature.outputs[0].layout;
    let packed = signature
        .inputs
        .iter()
        .all(|input| input.layout.is_contiguous() && input.shape() == out.shape());
    let (logical, cache, issued) = signature_access(signature);

    elementwise_candidates(ElementwiseSpec {
        isa,
        span: if packed {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel: out.numel(),
        worker_limit: cap_workers(query),
        flops_per_element: flops,
        logical_bytes: logical,
        issued_bytes: issued,
        cache_bytes: cache,
        dtype_bytes: out.element_stride() as u16,
        proposal: query.proposal(),
    })
}

// SAFETY: supports admits native complex inputs and exclusive packed outputs. The caller
// inferred broadcast shape; ranked writes are disjoint and all ranks join before return.
unsafe impl<const OP: u8, const VECTOR: bool> Kernel for Pointwise<OP, VECTOR> {
    type Attributes = ();
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        (!VECTOR
            || (OP != 3
                && super::simd::Isa::Avx2.host_available()
                && signature.inputs.iter().all(|input| {
                    input.layout.is_contiguous() && input.shape() == signature.outputs[0].shape()
                })))
            && (if OP == ABS {
                supports_abs(signature)
            } else {
                supports(signature, operands(OP).min(2))
            })
            && (if operands(OP) == 1 {
                signature.inputs[0].shape() == signature.outputs[0].shape()
            } else {
                super::broadcast::broadcast_output_equals(
                    signature.inputs[0].shape(),
                    signature.inputs[1].shape(),
                    signature.outputs[0].shape(),
                )
            })
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations_of(
            query,
            match OP {
                0 | 1 => 2,
                11.. => 40,
                _ => 6,
            },
            if VECTOR {
                IsaLane::Avx2
            } else {
                IsaLane::Scalar
            },
        )
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run_width::<OP, VECTOR>(&mut call)?;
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
        Pointwise::<OP>,
    )?;
    install_vector::<OP>(builder, operation)
}

/// Registers the scalar kernel of one unary body on `operation`.
pub(crate) fn install_unary<const OP: u8>(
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
        Pointwise::<OP>,
    )
}

pub(crate) fn run<const OP: u8>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    run_width::<OP, false>(call)
}

fn run_width<const OP: u8, const VECTOR: bool>(
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    // The input carries the complex width; `abs` writes the real counterpart.
    if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
        run_of::<C64, OP, VECTOR>(call)
    } else {
        run_of::<C128, OP, VECTOR>(call)
    }
}

struct Job<'a> {
    inputs: [*const u8; 3],
    output: *mut u8,
    channels: Channels<'a, 3>,
    numel: usize,
    packed: bool,
    // Keep the packed flag's measured placement after removing the failure cell.
    _layout_padding: usize,
}
// SAFETY: all input leases are immutable until joined completion.
unsafe impl Send for Job<'_> {}
// SAFETY: each rank owns disjoint destination elements.
unsafe impl Sync for Job<'_> {}

fn run_of<C: Complex, const OP: u8, const VECTOR: bool>(
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let layout = call.outputs()[0].spec().layout;
    let numel = layout.numel();

    if numel == 0 {
        return Ok(());
    }

    let inputs = call.inputs();
    let width = size_of::<C>();
    let packed = inputs
        .iter()
        .all(|input| input.spec().layout.is_contiguous() && input.spec().shape() == layout.shape());
    let mut strides: [Small<isize, 8>; 3] =
        std::array::from_fn(|_| Small::filled(layout.rank(), 0));
    let mut bases = [0isize; 3];
    let mut pointers = [std::ptr::null(); 3];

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
            strides: std::array::from_fn(|i| strides[i].as_slice()),
            bases,
        },
        numel,
        packed,
        _layout_padding: 0,
    };

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);
    call.run_ranked(workers, |rank| {
        let job = &job;
        let (mut start, end) = partition_contiguous(job.numel, rank, workers);
        if start == end {
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if VECTOR {
            // SAFETY: vector kernel admitted packed inputs, native complex width and AVX2.
            start += unsafe {
                self::packed::run::<OP>(
                    (job.inputs, job.output),
                    job.channels.bases,
                    (start, end, width),
                )
            };
        }

        let mut cursor = Segments::at(job.channels, start);
        let steps = cursor.steps();
        while start < end {
            let (offsets, count, steps) = if job.packed {
                (
                    std::array::from_fn(|i| job.channels.bases[i] + (start * width) as isize),
                    end - start,
                    [width as isize; 3],
                )
            } else {
                let run = cursor.next(end - start);
                (run.offsets, run.len, steps)
            };

            for lane in 0..count {
                let index = start + lane;
                // SAFETY: broadcast strides address initialized native complex elements;
                // each rank owns packed output start..end, with no overread at a tail.
                unsafe {
                    let left = job.inputs[0]
                        .offset(offsets[0] + lane as isize * steps[0])
                        .cast::<C>()
                        .read_unaligned();
                    let right = if operands(OP) == 1 {
                        C::ZERO
                    } else {
                        job.inputs[1]
                            .offset(offsets[1] + lane as isize * steps[1])
                            .cast::<C>()
                            .read_unaligned()
                    };
                    let third = if OP == 10 {
                        job.inputs[2]
                            .offset(offsets[2] + lane as isize * steps[2])
                            .cast::<C>()
                            .read_unaligned()
                    } else {
                        C::ZERO
                    };

                    let value = self::apply::apply::<C, OP>(left, right, third);
                    if OP == ABS {
                        job.output
                            .cast::<C::Real>()
                            .add(index)
                            .write_unaligned(value.real_part());
                    } else {
                        job.output.cast::<C>().add(index).write_unaligned(value);
                    }
                }
            }

            start += count;
        }
    })?;
    Ok(())
}

fn install_vector<const OP: u8>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
) -> Result<(), TensorError> {
    if OP == 3 {
        return Ok(());
    }

    let name = match OP {
        0 => "add_complex_avx2",
        1 => "sub_complex_avx2",
        2 => "mul_complex_avx2",
        _ => "square_complex_avx2",
    };

    super::simd::register_specialist(
        builder,
        super::simd::SpecialistReg {
            spec: KernelSpec {
                operation,
                identity: KernelIdentity {
                    name,
                    version: "1.0.0",
                },
                priority: 903,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            kernel: Pointwise::<OP, true>,
            feature: super::simd::Isa::Avx2.feature(),
        },
    )
}

/// Widen one complex value to the CPU scan accumulator (`complex<double>`).
#[inline]
pub(crate) fn scan_carry<C: Complex>(value: C) -> C128 {
    let (re, im) = value.parts();
    C128::new(re, im)
}

/// Round a `complex<double>` carry back to the published complex width, once per component.
#[inline]
pub(crate) fn scan_store<C: Complex>(carry: C128) -> C {
    C::from_parts(carry.re, carry.im)
}

/// The carry before the first element: `0` for a sum and `1` for a product.
#[inline]
pub(crate) fn scan_identity(product: bool) -> C128 {
    if product {
        C128::from_parts(1.0, 0.0)
    } else {
        C128::from_parts(0.0, 0.0)
    }
}

/// One ordered step. Products use LibTorch's C128 multiply; sums add the components.
#[inline]
pub(crate) fn scan_combine(carry: C128, value: C128, product: bool) -> C128 {
    if product {
        carry.fused_product(value)
    } else {
        carry + value
    }
}

/// True when both components compare equal to zero, including signed zero.
#[inline]
pub(crate) fn scan_is_zero(value: C128) -> bool {
    value.re == 0.0 && value.im == 0.0
}
