//! Complex vector norm. ATen `linalg_vector_norm` reduces the modulus and returns the real dtype.
//!
//! The VJP is the real modulus derivative times `z / |z|` (zero at the origin).

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::SavedValue;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree,
};
use crate::ops::norm::NormOptions;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::reduced_index::{PackedIndex, ReducedView, linear_index};
use crate::ops::shared::reduction::Reduction;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct ComplexNorm;

// SAFETY: inference admits one complex CPU input and a contiguous real output. Each row is written
// before the call returns.
unsafe impl Kernel for ComplexNorm {
    type Attributes = NormOptions;
    const DOMAIN: crate::KernelDomain = crate::KernelDomain::Complex;

    fn supports(&self, options: &NormOptions, signature: KernelSignature<'_>) -> bool {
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
            && output.layout.is_contiguous()
            && Reduction::prepare(input.shape(), &options.reduce()).is_ok_and(|plan| {
                plan.output_shape() == output.shape()
                    && !(plan.empty_domain() && crate::ops::norm::lacks_identity(options.p()))
            })
    }

    fn configurations(&self, _: &NormOptions, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        reduction_tree(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        options: &NormOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        execute((&options.reduce(), options.p()), &mut call)
    }
}

pub(in crate::ops::norm) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: crate::ops::norm::NORM,
            identity: KernelIdentity {
                name: "norm_complex_cpu",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY + 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ComplexNorm,
    )
}

pub(crate) fn execute(
    options: (&crate::ReduceOptions, f32),
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
        execute_typed::<C64>(options, call)
    } else {
        execute_typed::<C128>(options, call)
    }
}

fn execute_typed<C: Complex>(
    (options, order): (&crate::ReduceOptions, f32),
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let plan = Reduction::prepare(input.spec().layout.shape(), options)?;
    let destination = call.outputs()[0].as_mut_ptr();
    let wide = call.outputs()[0].spec().dtype == crate::F64_DTYPE.identity();
    let extent = plan.reduced_extent();

    for row in 0..plan.output_count() {
        let value = if extent == 0 {
            0.0
        } else {
            row_norm::<C>(
                &ReducedView {
                    source: input.as_ptr(),
                    layout: input.spec().layout,
                    plan: &plan,
                },
                (row, extent),
                order,
            )
        };

        // SAFETY: each row owns its output slot.
        unsafe {
            if wide {
                destination.cast::<f64>().add(row).write(value);
            } else {
                destination.cast::<f32>().add(row).write(value as f32);
            }
        }
    }

    Ok(KernelOutcome::Ready)
}

fn row_norm<C: Complex>(view: &ReducedView<'_>, span: (usize, usize), order: f32) -> f64 {
    let (row, extent) = span;
    let mut values = Vec::with_capacity(extent);

    for step in 0..extent {
        values.push(modulus::<C>(view, (row, step)));
    }

    finish(&values, order)
}

fn finish(values: &[f64], order: f32) -> f64 {
    if order == 0.0 {
        return values.iter().filter(|value| **value != 0.0).count() as f64;
    }

    if order == f32::INFINITY {
        return values.iter().copied().fold(0.0, f64::max);
    }

    if order == f32::NEG_INFINITY {
        return values.iter().copied().fold(f64::INFINITY, f64::min);
    }

    if order.to_bits() == 2.0f32.to_bits() {
        return values.iter().map(|value| value * value).sum::<f64>().sqrt();
    }

    let power = f64::from(order);
    values
        .iter()
        .map(|value| value.abs().powf(power))
        .sum::<f64>()
        .powf(1.0 / power)
}

fn modulus<C: Complex>(view: &ReducedView<'_>, index: (usize, usize)) -> f64 {
    let offset = view.offset(index);
    // SAFETY: the kernel retains the input and the offset addresses one element.
    let (real, imag) = unsafe { view.source.add(offset).cast::<C>().read_unaligned().parts() };
    real.hypot(imag)
}

pub(in crate::ops::norm) fn vjp(
    options: &NormOptions,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "norm cotangent is missing"))?;
    let input = saved
        .iter()
        .find(|value| value.origin() == crate::gradtrack::SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "norm input is missing"))?
        .tensor()?;
    let output = saved
        .iter()
        .find(|value| value.origin() == crate::gradtrack::SavedOrigin::output(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "norm output is missing"))?
        .tensor()?;

    gradient(options, (&input, &output, seed)).map(|gradient| vec![gradient])
}

pub(in crate::ops::norm) fn gradient(
    options: &NormOptions,
    tensors: (&Tensor, &Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    gradient_with((&options.reduce(), options.p()), tensors)
}

pub(crate) fn gradient_with(
    options: (&crate::ReduceOptions, f32),
    tensors: (&Tensor, &Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    if tensors.0.dtype().identity() == C64_DTYPE.identity() {
        write::<C64>(options, tensors)
    } else {
        write::<C128>(options, tensors)
    }
}

fn write<C: Complex>(
    (options, order): (&crate::ReduceOptions, f32),
    tensors: (&Tensor, &Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    let (input, output, seed) = tensors;
    let plan = Reduction::prepare(input.shape(), options)?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<C>(runtime, input.shape(), input.value().dtype())?;
    let input_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let extent = plan.reduced_extent();
    let mut coordinates = vec![0usize; input.rank()];

    for row in 0..plan.output_count() {
        let norm = read_real(output_lease.as_ptr(), output.layout(), row);
        let grad = read_real(seed_lease.as_ptr(), seed.layout(), row);
        let mut moduli = Vec::with_capacity(extent);
        for step in 0..extent {
            moduli.push(modulus::<C>(
                &ReducedView {
                    source: input_lease.as_ptr(),
                    layout: input.layout(),
                    plan: &plan,
                },
                (row, step),
            ));
        }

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

            let magnitude = moduli[step];
            let slope = modulus_slope(order, (norm, grad, magnitude), &moduli);
            let (grad_real, grad_imag) = if magnitude == 0.0 {
                (0.0, 0.0)
            } else {
                (slope * real / magnitude, slope * imag / magnitude)
            };

            let index = linear_index(
                &mut PackedIndex {
                    shape: input.shape(),
                    plan: &plan,
                    coordinates: &mut coordinates,
                },
                (row, step),
            );

            // SAFETY: each input element is written once.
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

    drop(seed_lease);
    drop(output_lease);
    drop(input_lease);

    Ok(publish_checked(runtime, checked))
}

fn modulus_slope(order: f32, terms: (f64, f64, f64), row: &[f64]) -> f64 {
    let (norm, grad, magnitude) = terms;

    if order == 0.0 {
        return 0.0;
    }
    if order == 1.0 {
        return grad;
    }
    if order.to_bits() == 2.0f32.to_bits() {
        return if norm == 0.0 {
            0.0
        } else {
            grad * magnitude / norm
        };
    }

    if order.is_infinite() {
        let tied = row
            .iter()
            .filter(|value| **value == norm || value.is_nan())
            .count();
        let share = if tied == 0 { 0.0 } else { grad / tied as f64 };
        return if magnitude == norm || magnitude.is_nan() {
            share
        } else {
            0.0
        };
    }

    let power = f64::from(order);
    if order < 1.0 {
        let root = norm.powf(1.0 - power);
        let raised = if magnitude == 0.0 {
            0.0
        } else {
            magnitude.powf(power - 1.0)
        };
        return raised * grad * root;
    }

    let factor = if norm == 0.0 {
        0.0
    } else {
        grad / norm.powf(power - 1.0)
    };
    magnitude.powf(power - 1.0) * factor
}

fn read_real(source: *const u8, layout: &crate::Layout, index: usize) -> f64 {
    let offset = crate::ops::shared::canonical::logical_offset(layout, index);
    // SAFETY: `index` is inside the realized real tensor.
    unsafe {
        if layout.element_stride() == 8 {
            source.add(offset).cast::<f64>().read_unaligned()
        } else {
            f64::from(source.add(offset).cast::<f32>().read_unaligned())
        }
    }
}

#[cfg(test)]
mod tests;
