//! `isnan`. Real Bool bytes. Every float, complex, Bool and integer dtype. No gradient edge.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::shared::detached_operation::detached_operation;
use crate::ops::shared::predicate::{
    CLASS_DTYPES, PredicateInstall, UNARY_EDGES, UNARY_SAVE, infer_classify, install_predicate,
};
use crate::ops::shared::wide_class;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

detached_operation!(
    /// Elementwise NaN test (`torch.isnan`) with a Bool result.
    ///
    /// Bool and integer values (every width) are not NaN. Nondifferentiable. Applied through
    /// [`Tensor::isnan`].
    struct IsNan,
    identity: ISNAN,
    name: "isnan",
    save: UNARY_SAVE,
    edges: UNARY_EDGES,
    infer: |inputs| infer_classify(inputs)
);

pub use kernels::cpu::{
    IsNanCpuAvx2Kernel, IsNanCpuAvx512Kernel, IsNanCpuScalarKernel, IsNanCpuSseKernel,
};

pub(crate) fn install_isnan(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<IsNan, _>(
        builder,
        PredicateInstall {
            identity: ISNAN,
            dtypes: DtypeDomain::OneOf(CLASS_DTYPES),
            input_arity: Arity::Exact(1),
            scalar_name: "isnan_cpu_scalar",
            scalar: IsNanCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                wide_class::install::<{ wide_class::NAN }>(
                    builder,
                    ISNAN,
                    ("isnan_wide_cpu", "isnan_complex_cpu"),
                )
            },
        },
    )
}

impl Tensor {
    /// Elementwise `isnan` (`torch.isnan`). Result is Bool.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
    pub fn isnan(&self) -> Result<Self, TensorError> {
        self.apply(IsNan)
    }
}

mod kernels;
#[cfg(test)]
mod tests;
