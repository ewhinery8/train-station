//! Complex `bmm` reuses the complex matmul tiles. Rank-3 batches do not broadcast.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

use crate::ops::bmm::{BMM, Bmm, bmm_axes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::bmm) struct BmmComplexCpuKernel;

// SAFETY: supports admits equal-batch complex signatures. The matmul tiles write every output
// element before returning.
unsafe impl Kernel for BmmComplexCpuKernel {
    type Attributes = Bmm;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(&self, _: &Bmm, signature: KernelSignature<'_>) -> bool {
        let ([left, right], [output]) = (signature.inputs, signature.outputs) else {
            return false;
        };
        let Some(dtype) = crate::ops::shared::complex::dtype(left.dtype) else {
            return false;
        };

        left.device == crate::runtime::CPU_DEVICE
            && right.dtype == left.dtype
            && output.dtype == left.dtype
            && right.device == crate::runtime::CPU_DEVICE
            && output.device == crate::runtime::CPU_DEVICE
            && left.layout.element_stride() == dtype.element_stride()
            && right.layout.element_stride() == dtype.element_stride()
            && output.layout.element_stride() == dtype.element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && bmm_axes(left.shape(), right.shape())
                .is_ok_and(|axes| output.shape() == [axes.batch, axes.rows, axes.n])
    }

    fn configurations(&self, _: &Bmm, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        crate::ops::matmul::contraction_configs(query, IsaLane::Scalar)
    }

    fn run(&self, _: &Bmm, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        crate::ops::matmul::execute_complex(&mut call)?;
        Ok(KernelOutcome::Ready)
    }
}

pub(in crate::ops::bmm) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: BMM,
            identity: KernelIdentity {
                name: "bmm_complex_cpu",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY + 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        BmmComplexCpuKernel,
    )
}

#[cfg(test)]
mod tests;
