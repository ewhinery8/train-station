//! Out-of-place broadcast less-than. Matches `torch.lt` / `lt.Tensor`. Returns Bool.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::shared::detached_operation::detached_operation;
use crate::ops::shared::predicate::{
    COMPARE_EDGES, COMPARE_SAVE, HALF_COMPARE_DTYPES, PredicateInstall, infer_compare_with_half,
    install_predicate,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

detached_operation!(
    /// Out-of-place broadcast less-than. Matches `torch.lt` / `lt.Tensor` on F32, F64, F16, Bf16 and
    /// integer CPU tensors.
    ///
    /// Two F16 or two Bf16 operands compare as the exact IEEE values (`-0 < +0` is false, any NaN
    /// operand gives false). A rank-zero integer or float operand against a dimensioned half promotes
    /// to that half; an integer or Bool against a half of either rank also compares in that half (each
    /// converting to it directly), and the two half formats promote to F32.
    ///
    /// Integers (Bool as a byte) of one dtype compare exactly by their own order, signed against
    /// unsigned by value, never through a float. A mixed pair promotes to the dtype of PyTorch's
    /// `result_type` (an integer with a float, or `F32` with `F64`, compares in the float dtype,
    /// the integer rounded to it first) and compares there. A pair PyTorch's `promoteTypes` cannot
    /// form (`u16`, `u32` or `u64` beside another integer or Bool of the same rank class, or beside a
    /// dimensioned Bool) is a [`crate::ErrorKind::Dtype`] error.
    ///
    /// Result is [`crate::Bool`]. IEEE: `NaN < x is false`. Nondifferentiable.
    struct Lt,
    identity: LT,
    name: "lt",
    promotion: PairwiseComparison,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_compare_with_half(inputs)
);

pub use kernels::cpu::{LtCpuAvx2Kernel, LtCpuAvx512Kernel, LtCpuScalarKernel, LtCpuSseKernel};
pub use kernels::f64::{
    LtF64CpuAvx2Kernel, LtF64CpuAvx512Kernel, LtF64CpuScalarKernel, LtF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_lt_int;
pub use kernels::int::{LtIntCpuAvx2Kernel, LtIntCpuPortableKernel};

pub(crate) fn install_lt(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<Lt, _>(
        builder,
        PredicateInstall {
            identity: LT,
            dtypes: DtypeDomain::OneOf(HALF_COMPARE_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "lt_cpu_scalar",
            scalar: LtCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                kernels::f64::install_kernels(builder)
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast less-than (`torch.lt` / `lt.Tensor`).
    ///
    /// IEEE NaN: `NaN < x is false`. Result is Bool.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].
    pub fn lt(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Lt, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
