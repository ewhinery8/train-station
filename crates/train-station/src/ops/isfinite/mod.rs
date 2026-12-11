//! `isfinite`. Real Bool bytes. Every float, complex, Bool and integer dtype. No gradient edge.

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
    /// Elementwise finiteness test (`torch.isfinite`) with a Bool result.
    ///
    /// Bool and integer values (every width) are finite. Nondifferentiable. Applied through
    /// [`Tensor::isfinite`].
    struct IsFinite,
    identity: ISFINITE,
    name: "isfinite",
    save: UNARY_SAVE,
    edges: UNARY_EDGES,
    infer: |inputs| infer_classify(inputs)
);

pub use kernels::cpu::{
    IsFiniteCpuAvx2Kernel, IsFiniteCpuAvx512Kernel, IsFiniteCpuScalarKernel, IsFiniteCpuSseKernel,
};

pub(crate) fn install_isfinite(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<IsFinite, _>(
        builder,
        PredicateInstall {
            identity: ISFINITE,
            dtypes: DtypeDomain::OneOf(CLASS_DTYPES),
            input_arity: Arity::Exact(1),
            scalar_name: "isfinite_cpu_scalar",
            scalar: IsFiniteCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                wide_class::install::<{ wide_class::FINITE }>(
                    builder,
                    ISFINITE,
                    ("isfinite_wide_cpu", "isfinite_complex_cpu"),
                )
            },
        },
    )
}

impl Tensor {
    /// Elementwise `isfinite` (`torch.isfinite`). Result is Bool.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
    pub fn isfinite(&self) -> Result<Self, TensorError> {
        self.apply(IsFinite)
    }
}

mod kernels;
#[cfg(test)]
mod tests;
