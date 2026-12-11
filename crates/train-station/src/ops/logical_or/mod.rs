//! Out-of-place broadcast logical OR. Numeric, complex, and Bool operands.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::logical_not::{OR, infer, install};
use crate::ops::shared::detached_operation::detached_operation;
use crate::ops::shared::predicate::{
    CLASS_DTYPES, COMPARE_EDGES, COMPARE_SAVE, PredicateInstall, install_predicate,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;
#[cfg(test)]
mod tests;

detached_operation!(
    /// Out-of-place broadcast logical OR (`torch.logical_or`) on any built-in dtype.
    ///
    /// Operands are read as truth values and the result is Bool; nondifferentiable. Applied
    /// through [`Tensor::logical_or`].
    struct LogicalOr,
    identity: LOGICAL_OR,
    name: "logical_or",
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer::<OR>(inputs)
);

pub use kernels::cpu::{
    LogicalOrCpuAvx2Kernel, LogicalOrCpuAvx512Kernel, LogicalOrCpuScalarKernel,
    LogicalOrCpuSseKernel,
};

pub(crate) fn install_logical_or(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<LogicalOr, _>(
        builder,
        PredicateInstall {
            identity: LOGICAL_OR,
            dtypes: DtypeDomain::OneOf(CLASS_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "logical_or_cpu_scalar",
            scalar: LogicalOrCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                install::<OR>(builder, LOGICAL_OR, "logical_or_truth_cpu")
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast logical OR (`torch.logical_or`) on any dtypes.
    ///
    /// Each operand is read as a truth value (`value != 0`, NaN true, a complex value true when
    /// either component is nonzero) and the dtypes may differ; the result is Bool. A non-Bool
    /// operand is converted to truth on the fly.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast,
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is unsupported or cannot be
    /// promoted, and [`ErrorKind::Device`](crate::ErrorKind::Device) for a device mismatch.
    pub fn logical_or(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(LogicalOr, &[other])
    }
}
