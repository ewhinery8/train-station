//! Integer `linear`. Weight stays `[N, K]` and is read as `Wᵀ`; bias is one wrapping add.
//!
//! No integer gradient. Empty K writes the bias (or zeros) and does not read K.
//! Two- and four-worker batch/column schedules are selected only by an explicit
//! configuration; the serial schedule is the default.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelDomain, KernelOutcome,
    KernelSignature, serial_direct,
};
use crate::ops::matmul::integer_contraction_dtype;
use crate::ops::shared::int::ops::register_integer_portable;
use crate::runtime::CPU_DEVICE;
use crate::runtime::RuntimeBuilder;

use crate::ops::linear::shape::linear_output_equals;
use crate::ops::linear::{LINEAR, Linear};

/// Portable blocked-scalar kernel for integer [`Linear`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LinearIntCpuKernel;

pub(in crate::ops::linear) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_integer_portable(
        builder,
        LINEAR,
        ("linear_int_cpu_portable", LinearIntCpuKernel),
    )
}

// SAFETY: integer CPU only; supports admits the signatures infer produces, including
// empty batch and empty K; dest is fully initialized; empty outputs write nothing;
// empty K writes zeros plus the bias and does not read the contraction.
unsafe impl Kernel for LinearIntCpuKernel {
    type Attributes = Linear;
    const DOMAIN: KernelDomain = KernelDomain::Integral;

    fn supports(&self, attributes: &Linear, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let Some(dtype) = inputs
            .first()
            .and_then(|spec| integer_contraction_dtype(spec.dtype))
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

    fn configurations(
        &self,
        _attributes: &Linear,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        if !crate::ops::linear::shape::simple_bias(query.signature().inputs) {
            return serial_direct(query, IsaLane::Scalar);
        }
        let weight = query.signature().inputs[1];
        let columns = if weight.rank() == 1 {
            1
        } else {
            weight.shape()[0]
        };
        crate::ops::matmul::integer_configurations(query, columns)
    }

    fn run(
        &self,
        _attributes: &Linear,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if crate::ops::linear::broadcast::needed(&call) {
            crate::ops::linear::broadcast::run_integer(&mut call);
        } else {
            crate::ops::matmul::run_linear(&mut call)?;
        }
        Ok(KernelOutcome::Ready)
    }
}
