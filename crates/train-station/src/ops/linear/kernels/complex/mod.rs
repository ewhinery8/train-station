//! Complex `linear`: `Y = X Wᵀ + b`, with no conjugate on the forward product.
//!
//! At K=0, fused `addmm` evaluates `b * (1+0i)` (including its zero signs);
//! the unfused path adds `b` to complex `+0`, as in pinned ATen 2.14.

use crate::dtype::{C64, C128, Complex};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::layout::Layout;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

use crate::ops::{
    linear::shape::{linear_output_equals, linear_shape},
    linear::{LINEAR, Linear, linear_configs},
};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct ComplexLinear;

// SAFETY: supports admits the complex signatures inference produces. Each output element is
// written once before the call returns.
unsafe impl Kernel for ComplexLinear {
    type Attributes = Linear;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(&self, attributes: &Linear, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let Some(dtype) = inputs
            .first()
            .and_then(|spec| crate::ops::shared::complex::dtype(spec.dtype))
        else {
            return false;
        };
        let expected = 2 + usize::from(attributes.bias());
        inputs.len() == expected
            && outputs.len() == 1
            && inputs.iter().chain(outputs.iter()).all(|spec| {
                spec.dtype == dtype.identity()
                    && spec.device == CPU_DEVICE
                    && spec.layout.element_stride() == dtype.element_stride()
            })
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && attributes.weight_vector() == (inputs[1].rank() == 1)
            && attributes.bias() == (inputs.len() == 3)
            && attributes.bias_scalar() == inputs.get(2).is_some_and(|bias| bias.rank() == 0)
            && linear_output_equals(inputs, outputs[0].shape())
    }

    fn configurations(&self, _: &Linear, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        linear_configs(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        attributes: &Linear,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == crate::C64_DTYPE.identity() {
            project::<C64>(attributes, &mut call)
        } else {
            project::<C128>(attributes, &mut call)
        }
    }
}

pub(in crate::ops::linear) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: LINEAR,
            identity: KernelIdentity {
                name: "linear_complex_cpu",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY + 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ComplexLinear,
    )
}

fn project<C: Complex>(
    attributes: &Linear,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0].spec().layout;
    let weight = call.inputs()[1].spec().layout;
    let (batch, rows, n, k) = linear_shape(input, weight, call.outputs()[0].spec().layout);

    let fused_bias = k == 0
        && call.inputs().get(2).is_some_and(|bias| {
            crate::ops::linear::shape::bias_is_fused(input, bias.spec().layout)
        });

    let input_ptr = call.inputs()[0].as_ptr();
    let weight_ptr = call.inputs()[1].as_ptr();
    let output = call.outputs()[0].as_mut_ptr();

    let bias = if attributes.bias() {
        let bias = call.inputs()[2];
        Some((
            bias.as_ptr(),
            crate::ops::linear::shape::bias_layout(
                input,
                bias.spec().layout,
                call.outputs()[0].spec().layout,
            )?,
        ))
    } else {
        None
    };

    for row in 0..batch * rows {
        for column in 0..n {
            let mut total = C::from_parts(0.0, 0.0);

            for lane in 0..k {
                let left = read::<C>(input_ptr, input, row * k + lane);
                let right = if attributes.weight_vector() {
                    read::<C>(weight_ptr, weight, lane)
                } else {
                    read::<C>(weight_ptr, weight, column * k + lane)
                };
                total = total + left * right;
            }

            if let Some((pointer, layout)) = &bias {
                let value =
                    crate::ops::linear::broadcast::read::<C>(*pointer, layout, row * n + column);
                total = if fused_bias {
                    value * C::from_parts(1.0, 0.0)
                } else {
                    total + value
                };
            }

            // SAFETY: each (row, column) owns one contiguous output element.
            unsafe { output.cast::<C>().add(row * n + column).write(total) };
        }
    }

    Ok(KernelOutcome::Ready)
}

fn read<C: Complex>(pointer: *const u8, layout: &Layout, index: usize) -> C {
    let mut rest = index;
    let mut offset = layout.byte_offset() as isize;
    let shape = layout.shape();
    let strides = layout.byte_strides();

    for axis in (0..shape.len()).rev() {
        let size = shape[axis].max(1);
        let coordinate = if shape[axis] == 0 { 0 } else { rest % size };
        rest /= size;
        offset = offset.wrapping_add((coordinate as isize).wrapping_mul(strides[axis]));
    }

    // SAFETY: `index` is a logical element of the retained operand.
    unsafe { pointer.wrapping_offset(offset).cast::<C>().read_unaligned() }
}

#[cfg(test)]
mod tests;
