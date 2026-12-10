//! Complex `logsumexp`: max of the real parts, then `log(sum(exp(x - max))) + max`.
//!
//! ATen (`ReduceOps.cpp::logsumexp_out_impl`) replaces an infinite max with zero before the
//! shift. The conjugate-Wirtinger VJP is `seed * conj(exp(x - result))`.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree,
};
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::complex::math;
use crate::ops::shared::reduced_index::{PackedIndex, ReducedView, linear_index};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::logsumexp) struct LogSumExpComplexCpuKernel;

// SAFETY: inference admits one complex CPU input and a contiguous complex output of the reduced
// shape. Each output row is written before the call returns.
unsafe impl Kernel for LogSumExpComplexCpuKernel {
    type Attributes = ReduceOptions;
    const DOMAIN: crate::KernelDomain = crate::KernelDomain::Complex;

    fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        supports(options, signature)
    }

    fn configurations(&self, _: &ReduceOptions, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        reduction_tree(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        options: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
            run::<C64>(options, &mut call)
        } else {
            run::<C128>(options, &mut call)
        }
    }
}

pub(in crate::ops::logsumexp) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: crate::ops::logsumexp::LOGSUMEXP,
            identity: KernelIdentity {
                name: "logsumexp_complex_cpu",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY + 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        LogSumExpComplexCpuKernel,
    )
}

pub(in crate::ops::logsumexp) fn vjp(
    options: &ReduceOptions,
    tensors: (&Tensor, &Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    if tensors.0.dtype().identity() == C64_DTYPE.identity() {
        gradient::<C64>(options, tensors)
    } else {
        gradient::<C128>(options, tensors)
    }
}

fn supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    let Some(dtype) = crate::ops::shared::complex::dtype(input.dtype) else {
        return false;
    };
    input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && output.dtype == input.dtype
        && input.layout.element_stride() == dtype.element_stride()
        && output.layout.element_stride() == dtype.element_stride()
        && output.layout.is_contiguous()
        && Reduction::prepare(input.shape(), options)
            .is_ok_and(|plan| output.shape() == plan.output_shape())
}

fn run<C: Complex>(
    options: &ReduceOptions,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let plan = Reduction::prepare(input.spec().layout.shape(), options)?;
    let source = input.as_ptr();
    let layout = input.spec().layout;
    let destination = call.outputs()[0].as_mut_ptr();
    let extent = plan.reduced_extent();

    for row in 0..plan.output_count() {
        let value = if extent == 0 {
            C::from_parts(f64::NEG_INFINITY, 0.0)
        } else {
            row_value::<C>(
                &ReducedView {
                    source,
                    layout,
                    plan: &plan,
                },
                row,
                extent,
            )
        };

        // SAFETY: rows partition the contiguous output.
        unsafe { destination.cast::<C>().add(row).write(value) };
    }

    Ok(KernelOutcome::Ready)
}

fn row_value<C: Complex>(view: &ReducedView<'_>, row: usize, extent: usize) -> C {
    let mut max_real = f64::NEG_INFINITY;
    let mut nan = false;

    for step in 0..extent {
        let (real, imag) = read::<C>(view, (row, step)).parts();
        if real.is_nan() || imag.is_nan() {
            nan = true;
        } else if real > max_real {
            max_real = real;
        }
    }

    if nan {
        return C::from_parts(f64::NAN, f64::NAN);
    }

    let shift = if max_real.is_finite() {
        C::from_parts(max_real, 0.0)
    } else {
        C::from_parts(0.0, 0.0)
    };

    let mut total = C::from_parts(0.0, 0.0);
    for step in 0..extent {
        let value = read::<C>(view, (row, step));
        total = total + math::exp(value - shift);
    }

    math::log(total) + shift
}

fn gradient<C: Complex>(
    options: &ReduceOptions,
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
        let result = read_tensor::<C>(output, &output_lease, row);
        let scale = read_tensor::<C>(seed, &seed_lease, row);

        for step in 0..extent {
            let offset = plan.element_offset(input.layout(), (row, step));
            // SAFETY: the offset addresses an initialized input element of this row.
            let value = unsafe {
                input_lease
                    .as_ptr()
                    .add(offset)
                    .cast::<C>()
                    .read_unaligned()
            };

            let gradient = scale * math::exp(value - result).conj();
            let index = linear_index(
                &mut PackedIndex {
                    shape: input.shape(),
                    plan: &plan,
                    coordinates: &mut coordinates,
                },
                (row, step),
            );

            // SAFETY: each input element is written once into the exclusive packed gradient.
            unsafe {
                checked
                    .allocation
                    .as_mut_ptr()
                    .cast::<C>()
                    .add(index)
                    .write(gradient);
            }
        }
    }

    drop(seed_lease);
    drop(output_lease);
    drop(input_lease);

    Ok(publish_checked(runtime, checked))
}

fn read<C: Complex>(view: &ReducedView<'_>, index: (usize, usize)) -> C {
    let offset = view.offset(index);
    // SAFETY: the kernel call retains the input, and the offset is inside that layout.
    unsafe { view.source.add(offset).cast::<C>().read_unaligned() }
}

fn read_tensor<C: Complex>(
    tensor: &Tensor,
    lease: &crate::memory::StorageLease,
    index: usize,
) -> C {
    let offset = logical_offset(tensor.layout(), index);
    // SAFETY: `index` is inside the realized tensor.
    unsafe { lease.as_ptr().add(offset).cast::<C>().read_unaligned() }
}

#[cfg(test)]
mod tests;
