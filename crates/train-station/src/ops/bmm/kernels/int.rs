//! Integer `bmm`. Same blocked scalar body as integer `matmul`; no gradient.
//! Two- and four-worker batch/column schedules are selected only by an explicit
//! configuration; the serial schedule is the default.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelDomain, KernelOutcome,
    KernelSignature,
};
use crate::ops::matmul::integer_contraction_dtype;
use crate::ops::shared::int::ops::register_integer_portable;
use crate::runtime::CPU_DEVICE;
use crate::runtime::RuntimeBuilder;

use crate::ops::bmm::{BMM, Bmm, bmm_output_equals};

/// Portable blocked-scalar kernel for integer [`Bmm`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BmmIntCpuKernel;

pub(in crate::ops::bmm) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_integer_portable(builder, BMM, ("bmm_int_cpu_portable", BmmIntCpuKernel))
}

// SAFETY: integer CPU only; supports admits the rank-3 equal-batch signatures infer
// produces, including empty batch and empty K; dest is fully initialized; empty
// outputs write nothing; empty K writes zeros and does not read the contraction.
unsafe impl Kernel for BmmIntCpuKernel {
    type Attributes = Bmm;
    const DOMAIN: KernelDomain = KernelDomain::Integral;

    fn supports(&self, _attributes: &Bmm, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let [left, right] = inputs else {
            return false;
        };
        let [output] = outputs else {
            return false;
        };
        let Some(dtype) = integer_contraction_dtype(left.dtype) else {
            return false;
        };
        right.dtype == left.dtype
            && output.dtype == dtype.identity()
            && left.device == CPU_DEVICE
            && right.device == CPU_DEVICE
            && output.device == CPU_DEVICE
            && left.layout.element_stride() == dtype.element_stride()
            && right.layout.element_stride() == dtype.element_stride()
            && output.layout.element_stride() == dtype.element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && bmm_output_equals(left.shape(), right.shape(), output.shape())
    }

    fn configurations(&self, _attributes: &Bmm, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        crate::ops::matmul::integer_configurations(query, query.signature().inputs[1].shape()[2])
    }

    fn run(
        &self,
        _attributes: &Bmm,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        crate::ops::matmul::run_pair(&mut call)?;
        Ok(KernelOutcome::Ready)
    }
}
