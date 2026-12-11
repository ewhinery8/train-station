//! Out-of-place broadcast logical AND. Numeric, complex, and Bool operands.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::logical_not::{AND, infer, install};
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
    /// Out-of-place broadcast logical AND (`torch.logical_and`) on any built-in dtype.
    ///
    /// Operands are read as truth values and the result is Bool; nondifferentiable. Applied
    /// through [`Tensor::logical_and`].
    struct LogicalAnd,
    identity: LOGICAL_AND,
    name: "logical_and",
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer::<AND>(inputs)
);

pub use kernels::cpu::{
    LogicalAndCpuAvx2Kernel, LogicalAndCpuAvx512Kernel, LogicalAndCpuScalarKernel,
    LogicalAndCpuSseKernel,
};

pub(crate) fn install_logical_and(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<LogicalAnd, _>(
        builder,
        PredicateInstall {
            identity: LOGICAL_AND,
            dtypes: DtypeDomain::OneOf(CLASS_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "logical_and_cpu_scalar",
            scalar: LogicalAndCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                install::<AND>(builder, LOGICAL_AND, "logical_and_truth_cpu")
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast logical AND (`torch.logical_and`) on any dtypes.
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
    pub fn logical_and(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(LogicalAnd, &[other])
    }
}
