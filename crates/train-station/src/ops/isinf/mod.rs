//! `isinf`. Real Bool bytes. Every float, complex, Bool and integer dtype. No gradient edge.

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
    /// Elementwise infinity test (`torch.isinf`) with a Bool result.
    ///
    /// Bool and integer values (every width) are not infinite. Nondifferentiable. Applied through
    /// [`Tensor::isinf`].
    struct IsInf,
    identity: ISINF,
    name: "isinf",
    save: UNARY_SAVE,
    edges: UNARY_EDGES,
    infer: |inputs| infer_classify(inputs)
);

pub use kernels::cpu::{
    IsInfCpuAvx2Kernel, IsInfCpuAvx512Kernel, IsInfCpuScalarKernel, IsInfCpuSseKernel,
};

pub(crate) fn install_isinf(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<IsInf, _>(
        builder,
        PredicateInstall {
            identity: ISINF,
            dtypes: DtypeDomain::OneOf(CLASS_DTYPES),
            input_arity: Arity::Exact(1),
            scalar_name: "isinf_cpu_scalar",
            scalar: IsInfCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                wide_class::install::<{ wide_class::INFINITE }>(
                    builder,
                    ISINF,
                    ("isinf_wide_cpu", "isinf_complex_cpu"),
                )
            },
        },
    )
}

impl Tensor {
    /// Elementwise `isinf` (`torch.isinf`). Result is Bool.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
    pub fn isinf(&self) -> Result<Self, TensorError> {
        self.apply(IsInf)
    }
}

mod kernels;
#[cfg(test)]
mod tests;
