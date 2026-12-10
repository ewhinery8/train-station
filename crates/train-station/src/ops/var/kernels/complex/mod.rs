//! Complex variance is `var(real) + var(imag)`. The result is the real component dtype.
//!
//! ATen splits the complex tensor and runs the real kernel on each part (`ReduceOps.cpp`). The
//! standard deviation is the square root of that sum. The VJP applies the real moment coefficient
//! to each part.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree,
};
use crate::operation::OperationIdentity;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::reduced_index::{PackedIndex, ReducedView, linear_index};
use crate::ops::shared::reduction::Reduction;
use crate::ops::var::VarOptions;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Moment<const SQRT: bool>;

// SAFETY: inference admits one complex CPU input and a contiguous real output of the reduced
// shape. Each output row is written before the call returns.
unsafe impl<const SQRT: bool> Kernel for Moment<SQRT> {
    type Attributes = VarOptions;
    const DOMAIN: crate::KernelDomain = crate::KernelDomain::Complex;

    fn supports(&self, options: &VarOptions, signature: KernelSignature<'_>) -> bool {
        supports(options, signature)
    }

    fn configurations(&self, _: &VarOptions, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        reduction_tree(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        options: &VarOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let wide = call.inputs()[0].spec().dtype != C64_DTYPE.identity();
        if wide {
            execute::<C128, SQRT>(options, &mut call, true)
        } else {
            execute::<C64, SQRT>(options, &mut call, false)
        }
    }
}

pub(crate) struct ComplexKernel {
    pub operation: OperationIdentity,
    pub name: &'static str,
    pub sqrt: bool,
}

pub(in crate::ops::var) fn install(
    builder: &mut RuntimeBuilder,
    kernel: ComplexKernel,
) -> Result<(), TensorError> {
    if kernel.sqrt {
        register::<true>(builder, kernel.operation, kernel.name)
    } else {
        register::<false>(builder, kernel.operation, kernel.name)
    }
}

fn register<const SQRT: bool>(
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
            priority: DEFAULT_KERNEL_PRIORITY + 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        Moment::<SQRT>,
    )
}

fn supports(options: &VarOptions, signature: KernelSignature<'_>) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };

    let Some(dtype) = crate::ops::shared::complex::dtype(input.dtype) else {
        return false;
    };

    let real = if dtype.identity() == C64_DTYPE.identity() {
        crate::F32_DTYPE.identity()
    } else {
        crate::F64_DTYPE.identity()
    };

    input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && output.dtype == real
        && input.layout.element_stride() == dtype.element_stride()
        && output.layout.is_contiguous()
        && Reduction::prepare(input.shape(), &options.reduce())
            .is_ok_and(|plan| plan.output_shape() == output.shape())
}

fn execute<C: Complex, const SQRT: bool>(
    options: &VarOptions,
    call: &mut KernelCall<'_>,
    wide: bool,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let plan = Reduction::prepare(input.spec().layout.shape(), &options.reduce())?;
    let source = input.as_ptr();
    let layout = input.spec().layout;
    let destination = call.outputs()[0].as_mut_ptr();
    let extent = plan.reduced_extent();

    for row in 0..plan.output_count() {
        let view = ReducedView {
            source,
            layout,
            plan: &plan,
        };
        let mut value = moment::<C>(&view, (row, extent), options.correction());
        if SQRT {
            value = value.sqrt();
        }
        store(destination, (row, value), wide);
    }

    Ok(KernelOutcome::Ready)
}

fn moment<C: Complex>(view: &ReducedView<'_>, span: (usize, usize), correction: usize) -> f64 {
    let (row, extent) = span;

    if extent == 0 {
        return f64::NAN;
    }

    let mut real_sum = 0.0f64;
    let mut imag_sum = 0.0f64;
    for step in 0..extent {
        let (real, imag) = read::<C>(view, (row, step));
        real_sum += real;
        imag_sum += imag;
    }

    let scale = extent as f64;
    let mean_real = real_sum / scale;
    let mean_imag = imag_sum / scale;

    let mut squares = 0.0f64;
    for step in 0..extent {
        let (real, imag) = read::<C>(view, (row, step));
        let real_delta = real - mean_real;
        let imag_delta = imag - mean_imag;
        squares += real_delta * real_delta + imag_delta * imag_delta;
    }

    squares / extent.saturating_sub(correction) as f64
}

fn read<C: Complex>(view: &ReducedView<'_>, index: (usize, usize)) -> (f64, f64) {
    let offset = view.offset(index);
    // SAFETY: the kernel retains the input and the offset addresses one element.
    unsafe { view.source.add(offset).cast::<C>().read_unaligned().parts() }
}

fn store(destination: *mut u8, slot: (usize, f64), wide: bool) {
    let (index, value) = slot;
    // SAFETY: `index` is an output row this call owns.
    unsafe {
        if wide {
            destination.cast::<f64>().add(index).write(value);
        } else {
            destination.cast::<f32>().add(index).write(value as f32);
        }
    }
}

pub(in crate::ops::var) fn gradient<const SQRT: bool>(
    options: &VarOptions,
    tensors: (&Tensor, Option<&Tensor>, &Tensor),
) -> Result<Tensor, TensorError> {
    if tensors.0.dtype().identity() == C64_DTYPE.identity() {
        write_gradient::<C64, SQRT>(options, tensors)
    } else {
        write_gradient::<C128, SQRT>(options, tensors)
    }
}

fn write_gradient<C: Complex, const SQRT: bool>(
    options: &VarOptions,
    tensors: (&Tensor, Option<&Tensor>, &Tensor),
) -> Result<Tensor, TensorError> {
    let (input, output, seed) = tensors;
    let plan = Reduction::prepare(input.shape(), &options.reduce())?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<C>(runtime, input.shape(), input.value().dtype())?;

    let input_lease = Value::realize(input.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let output_lease = output
        .map(|tensor| Value::realize(tensor.value()))
        .transpose()?;

    let extent = plan.reduced_extent();
    let whole = options.dims().is_empty() || input.shape().is_empty();
    let mut coordinates = vec![0usize; input.rank()];

    if extent > 0 {
        for row in 0..plan.output_count() {
            let (mean_real, mean_imag, variance) = row_mean::<C>(
                &ReducedView {
                    source: input_lease.as_ptr(),
                    layout: input.layout(),
                    plan: &plan,
                },
                (row, extent),
                options.correction(),
            );

            let mut scale = read_real(seed_lease.as_ptr(), seed.layout(), row);
            if SQRT {
                let std = output_lease
                    .as_ref()
                    .zip(output)
                    .map_or(variance.sqrt(), |(lease, tensor)| {
                        read_real(lease.as_ptr(), tensor.layout(), row)
                    });
                scale = if std == 0.0 { 0.0 } else { scale / (std * 2.0) };
            }

            let degrees = extent as f64 - options.correction() as f64;
            let limit = whole && degrees <= 0.0;
            let coefficient = if limit { scale } else { 2.0 / degrees * scale };

            for step in 0..extent {
                let offset = plan.element_offset(input.layout(), (row, step));
                // SAFETY: the offset addresses one initialized input element.
                let (real, imag) = unsafe {
                    input_lease
                        .as_ptr()
                        .add(offset)
                        .cast::<C>()
                        .read_unaligned()
                        .parts()
                };

                let (grad_real, grad_imag) = if limit {
                    let real_limit = if real == mean_real {
                        f64::NAN
                    } else {
                        f64::INFINITY
                    };
                    let imag_limit = if imag == mean_imag {
                        f64::NAN
                    } else {
                        f64::INFINITY
                    };
                    (coefficient * real_limit, coefficient * imag_limit)
                } else {
                    (
                        coefficient * (real - mean_real),
                        coefficient * (imag - mean_imag),
                    )
                };

                let index = linear_index(
                    &mut PackedIndex {
                        shape: input.shape(),
                        plan: &plan,
                        coordinates: &mut coordinates,
                    },
                    (row, step),
                );

                // SAFETY: each input element is written once into the packed gradient.
                unsafe {
                    checked
                        .allocation
                        .as_mut_ptr()
                        .cast::<C>()
                        .add(index)
                        .write(C::from_parts(grad_real, grad_imag));
                }
            }
        }
    }

    drop(output_lease);
    drop(seed_lease);
    drop(input_lease);

    Ok(publish_checked(runtime, checked))
}

fn row_mean<C: Complex>(
    view: &ReducedView<'_>,
    span: (usize, usize),
    correction: usize,
) -> (f64, f64, f64) {
    let (row, extent) = span;
    let variance = moment::<C>(view, span, correction);

    let mut real_sum = 0.0f64;
    let mut imag_sum = 0.0f64;
    for step in 0..extent {
        let (real, imag) = read::<C>(view, (row, step));
        real_sum += real;
        imag_sum += imag;
    }

    (real_sum / extent as f64, imag_sum / extent as f64, variance)
}

fn read_real(source: *const u8, layout: &crate::Layout, index: usize) -> f64 {
    let offset = crate::ops::shared::canonical::logical_offset(layout, index);
    // SAFETY: `index` is inside the realized real tensor.
    unsafe {
        if layout.element_stride() == 8 {
            f64::from_bits(source.add(offset).cast::<f64>().read_unaligned().to_bits())
        } else {
            f64::from(source.add(offset).cast::<f32>().read_unaligned())
        }
    }
}

#[cfg(test)]
mod tests;
