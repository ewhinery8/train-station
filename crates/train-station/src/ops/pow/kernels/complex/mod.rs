//! Complex `pow` on C64 and C128.
//!
//! Principal power is `exp(y * log(x))`, with the C99 Annex G complex product: four rounded
//! products, and infinity/NaN recovery only when both components are NaN. The product below
//! is adapted from the MIT-licensed LLVM compiler-rt implementation. Exponential and logarithm
//! are supplied by the shared `complex_math` module. There is no `x == 0`
//! shortcut on this path: `0^0` is `exp(0 * (-inf + 0i))`, whose recovered product is NaN.
//!
//! The scalar overload keeps ATen's order of specializations: exponent 0 fills one, 1 copies
//! the base, 0.5, -0.5 and -1 are the complex `sqrt`, `rsqrt` and `reciprocal` kernels, 2 and 3
//! are products, -2 is `1 / (x * x)`, and anything else is principal power with exponent `(e, 0)`
//! rounded to the component width.
//!
//! Adjoints live in `complex_adjoint` and follow ATen's `pow_backward*` formulas.

use crate::dtype::{C64_DTYPE, C128_DTYPE, Complex, DtypeIdentity};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelDomain, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec, partition_contiguous,
};
use crate::operation::OperationIdentity;
use crate::ops::pow::{POW, POW_SCALAR};
use crate::ops::shared::broadcast::broadcast_output_equals;
use crate::ops::shared::complex::math;
use crate::ops::shared::complex::{configurations, supports};
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments};
use crate::ops::shared::small::Small;
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};
use crate::tensor::ScalarRhs;

/// The complex dtypes of `pow`.
pub(in crate::ops::pow) const COMPLEX_DTYPES: &[DtypeIdentity] =
    &[C64_DTYPE.identity(), C128_DTYPE.identity()];

/// Priority of the complex band, as every other complex kernel registers.
const COMPLEX_PRIORITY: i32 = 900;

/// `value` rounded to the component width of `C`.
#[inline(always)]
fn round<C: Complex>(value: f64) -> f64 {
    C::from_parts(value, 0.0).parts().0
}

// LLVM compiler-rt 7.1.0, lib/builtins/muldc3.c, used under its MIT option:
// https://github.com/llvm/llvm-project/blob/llvmorg-7.1.0/compiler-rt/lib/builtins/muldc3.c
// Copyright (c) 2009-2015 by the contributors listed in CREDITS.TXT
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

/// Native-width complex product with Annex G infinity recovery.
// Provenance: LLVM compiler-rt 7.1.0 muldc3.c (MIT, notice above), adapted over component pairs.
pub(in crate::ops::pow) fn annex_product<C: Complex>(left: C, right: C) -> C {
    let (left_real, left_imag) = left.parts();
    let (right_real, right_imag) = right.parts();
    let (real_real, imag_imag, real_imag, imag_real) = (
        round::<C>(left_real * right_real),
        round::<C>(left_imag * right_imag),
        round::<C>(left_real * right_imag),
        round::<C>(left_imag * right_real),
    );
    let real = round::<C>(real_real - imag_imag);
    let imaginary = round::<C>(real_imag + imag_real);

    if !real.is_nan() || !imaginary.is_nan() {
        return C::from_parts(real, imaginary);
    }

    let infinite_left = left_real.is_infinite() || left_imag.is_infinite();
    let infinite_right = right_real.is_infinite() || right_imag.is_infinite();
    let overflowing_product = [real_real, imag_imag, real_imag, imag_real]
        .into_iter()
        .any(f64::is_infinite);
    if !infinite_left && !infinite_right && !overflowing_product {
        return C::from_parts(real, imaginary);
    }

    // Box an infinite operand to its signed unit direction, and suppress NaN components
    // only on this recovery path. A finite product with one NaN component stays untouched.
    let normalize = |components: [f64; 2], infinite: bool| {
        components.map(|value| {
            if infinite {
                f64::from(u8::from(value.is_infinite())).copysign(value)
            } else if value.is_nan() {
                0.0f64.copysign(value)
            } else {
                value
            }
        })
    };
    let [left_real, left_imag] = normalize([left_real, left_imag], infinite_left);
    let [right_real, right_imag] = normalize([right_real, right_imag], infinite_right);

    C::from_parts(
        f64::INFINITY * (left_real * right_real - left_imag * right_imag),
        f64::INFINITY * (left_real * right_imag + left_imag * right_real),
    )
}

/// Principal power with the logarithm's negative-real-axis cut.
// Provenance: the mathematical definition exp(exponent * log(base)); ISO C N1570
// 7.3.8.2 specifies the principal power's branch cut. No upstream implementation is copied.
pub(in crate::ops::pow) fn power<C: Complex>(base: C, exponent: C) -> C {
    let logarithm = math::log(base);
    let product = annex_product(exponent, logarithm);
    math::exp(product)
}

/// `base ^ exponent` for a real scalar exponent, in ATen's order of specializations.
pub(in crate::ops::pow) fn scalar_power<C: Complex>(base: C, exponent: f64) -> C {
    let one = C::from_parts(1.0, 0.0);
    if exponent == 0.0 {
        one
    } else if exponent == 1.0 {
        base
    } else if exponent == 0.5 {
        base.sqrt_native()
    } else if exponent == -0.5 {
        one.quotient(base.sqrt_native())
    } else if exponent == -1.0 {
        one.quotient(base)
    } else if exponent == 2.0 {
        base * base
    } else if exponent == 3.0 {
        (base * base) * base
    } else if exponent == -2.0 {
        one.quotient(base * base)
    } else {
        power(base, C::from_parts(exponent, 0.0))
    }
}

pub(in crate::ops::pow) fn scalar_value<C: Complex>(exponent: ScalarRhs) -> C {
    let imaginary = match exponent {
        ScalarRhs::C64(_, imaginary) => f64::from(f32::from_bits(imaginary)),
        ScalarRhs::C128(_, imaginary) => f64::from_bits(imaginary),
        _ => 0.0,
    };
    let real = if size_of::<C>() == 8 {
        f64::from(exponent.real_f32())
    } else {
        exponent.real_f64()
    };

    C::from_parts(real, imaginary)
}

pub(in crate::ops::pow) fn wrapped_scalar_power<C: Complex>(base: C, exponent: ScalarRhs) -> C {
    let value = scalar_value::<C>(exponent);
    let original = scalar_value::<crate::dtype::C128>(exponent);
    let real = exponent.real_f64();

    if original.im == 0.0
        && (matches!(real, 0.0 | 1.0 | 0.5 | -0.5 | -1.0 | 2.0 | 3.0 | -2.0)
            || !matches!(exponent, ScalarRhs::C64(_, _) | ScalarRhs::C128(_, _)))
    {
        scalar_power(base, real)
    } else {
        power(base, value)
    }
}

/// One call's operands, as the workers see them.
struct Job<'a, const N: usize> {
    inputs: [*const u8; N],
    output: *mut u8,
    channels: Channels<'a, N>,
    numel: usize,
    packed: bool,
}
// SAFETY: all input leases are immutable until joined completion.
unsafe impl<const N: usize> Send for Job<'_, N> {}
// SAFETY: each rank owns disjoint destination elements.
unsafe impl<const N: usize> Sync for Job<'_, N> {}

/// Applies `body` to `N` operands per element over live broadcast strides, writing the packed
/// output. Every rank computes the same pure function of its operands, so the bits do not
/// depend on the worker count, the layout or the tail.
pub(in crate::ops::pow) fn run_elements<C: Complex, const N: usize>(
    call: &mut KernelCall<'_>,
    body: impl Fn([C; N]) -> C + Sync,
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
    let mut strides: [Small<isize, 8>; N] =
        std::array::from_fn(|_| Small::filled(layout.rank(), 0));
    let mut bases = [0isize; N];
    let mut pointers = [std::ptr::null(); N];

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
            strides: std::array::from_fn(|index| strides[index].as_slice()),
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

        if start == end {
            return;
        }

        let mut cursor = Segments::at(job.channels, start);
        let steps = cursor.steps();
        while start < end {
            let (offsets, count, steps) = if job.packed {
                (
                    std::array::from_fn(|index| {
                        job.channels.bases[index] + (start * width) as isize
                    }),
                    end - start,
                    [width as isize; N],
                )
            } else {
                let run = cursor.next(end - start);
                (run.offsets, run.len, steps)
            };

            for lane in 0..count {
                // SAFETY: broadcast strides address initialized native complex elements; each
                // rank owns packed output start..end, with no overread at a tail.
                unsafe {
                    let operands: [C; N] = std::array::from_fn(|index| {
                        job.inputs[index]
                            .offset(offsets[index] + lane as isize * steps[index])
                            .cast::<C>()
                            .read_unaligned()
                    });
                    job.output
                        .cast::<C>()
                        .add(start + lane)
                        .write_unaligned(body(operands));
                }
            }

            start += count;
        }
    })
}

/// Dispatches `body` on the component width of the first input.
macro_rules! run_width {
    ($call:expr, $count:literal, $body:expr) => {{
        if $call.inputs()[0].spec().dtype == $crate::dtype::C64_DTYPE.identity() {
            $crate::ops::pow::kernels::complex::run_elements::<$crate::dtype::C64, $count>(
                $call, $body,
            )?;
        } else {
            $crate::ops::pow::kernels::complex::run_elements::<$crate::dtype::C128, $count>(
                $call, $body,
            )?;
        }
        Ok($crate::kernel::KernelOutcome::Ready)
    }};
}
pub(in crate::ops::pow) use run_width;

/// Tensor-tensor complex power.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowComplexCpuKernel;

// SAFETY: `supports` admits native complex inputs and an exclusive packed output of the
// broadcast shape; ranked writes are disjoint and all ranks join before return.
unsafe impl Kernel for PowComplexCpuKernel {
    type Attributes = ();
    const DOMAIN: KernelDomain = KernelDomain::Complex;

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        supports(signature, 2)
            && broadcast_output_equals(
                signature.inputs[0].shape(),
                signature.inputs[1].shape(),
                signature.outputs[0].shape(),
            )
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, 40)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run_width!(&mut call, 2, |[base, exponent]| power(base, exponent))
    }
}

/// Tensor-scalar complex power with a wrapped exponent attribute.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarComplexCpuKernel;

// SAFETY: as for the tensor kernel, with one native complex input of the output's shape.
unsafe impl Kernel for PowScalarComplexCpuKernel {
    type Attributes = ScalarRhs;
    const DOMAIN: KernelDomain = KernelDomain::Complex;

    fn supports(&self, _: &ScalarRhs, signature: KernelSignature<'_>) -> bool {
        supports(signature, 1) && signature.inputs[0].shape() == signature.outputs[0].shape()
    }

    fn configurations(&self, _: &ScalarRhs, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, 40)
    }

    fn run(
        &self,
        exponent: &ScalarRhs,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let exponent = *exponent;
        run_width!(&mut call, 1, |[base]| wrapped_scalar_power(base, exponent))
    }
}

pub(in crate::ops::pow) fn register<K: Kernel>(
    builder: &mut RuntimeBuilder,
    operation: (OperationIdentity, &'static str),
    kernel: K,
) -> Result<(), TensorError> {
    let (operation, name) = operation;
    builder.register_kernel(
        KernelSpec {
            operation,
            identity: KernelIdentity {
                name,
                version: "1.0.0",
            },
            priority: COMPLEX_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        kernel,
    )
}

/// Registers the complex kernels of `pow` and `pow_scalar` and the internal adjoint operation.
pub(in crate::ops::pow) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register(builder, (POW, "pow_complex_cpu"), PowComplexCpuKernel)?;
    register(
        builder,
        (POW_SCALAR, "pow_scalar_complex_cpu"),
        PowScalarComplexCpuKernel,
    )?;
    crate::ops::pow::backward::complex_adjoint::install(builder)
}

#[cfg(test)]
mod tests;
