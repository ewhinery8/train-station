//! Out-of-place logical NOT. Numeric, complex, and Bool operands.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::shared::detached_operation::detached_operation;
use crate::ops::shared::predicate::{
    CLASS_DTYPES, PredicateInstall, UNARY_EDGES, UNARY_SAVE, install_predicate,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;
#[cfg(test)]
mod tests;
mod truth;

pub(crate) use truth::{AND, NOT, OR, infer, install};

detached_operation!(
    /// Out-of-place logical NOT (`torch.logical_not`) on any built-in dtype.
    ///
    /// Each element is read as a truth value and the result is Bool; nondifferentiable. Applied
    /// through [`Tensor::logical_not`].
    struct LogicalNot,
    identity: LOGICAL_NOT,
    name: "logical_not",
    save: UNARY_SAVE,
    edges: UNARY_EDGES,
    infer: |inputs| infer::<NOT>(inputs)
);

pub use kernels::cpu::{
    LogicalNotCpuAvx2Kernel, LogicalNotCpuAvx512Kernel, LogicalNotCpuScalarKernel,
    LogicalNotCpuSseKernel,
};

pub(crate) fn install_logical_not(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<LogicalNot, _>(
        builder,
        PredicateInstall {
            identity: LOGICAL_NOT,
            dtypes: DtypeDomain::OneOf(CLASS_DTYPES),
            input_arity: Arity::Exact(1),
            scalar_name: "logical_not_cpu_scalar",
            scalar: LogicalNotCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                install::<NOT>(builder, LOGICAL_NOT, "logical_not_truth_cpu")
            },
        },
    )
}

impl Tensor {
    /// Out-of-place logical NOT (`torch.logical_not`) on any dtype.
    ///
    /// Each element is read as a truth value (`value != 0`, NaN true, a complex value true when
    /// either component is nonzero); the result is Bool.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
    pub fn logical_not(&self) -> Result<Self, TensorError> {
        self.apply(LogicalNot)
    }
}
