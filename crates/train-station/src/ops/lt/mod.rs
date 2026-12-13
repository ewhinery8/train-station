//! Out-of-place broadcast less-than. Matches `torch.lt` / `lt.Tensor`. Returns Bool.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::{
    shared::detached_operation::detached_operation,
    shared::predicate::{
        COMPARE_EDGES, COMPARE_SAVE, HALF_COMPARE_DTYPES, PredicateInstall,
        infer_compare_with_half, install_predicate,
    },
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

detached_operation!(
    /// Out-of-place broadcast less-than (`torch.lt`) on F32, F64, F16, BF16 and the integer dtypes.
    ///
    /// Halves compare as exact IEEE values (`-0 < +0` is false, a NaN operand gives false). An
    /// integer or Bool operand against a half, and a rank-zero operand of any real dtype against a
    /// dimensioned half, compare in that half; the two half formats promote to F32.
    ///
    /// Integers of one dtype compare exactly by their own order, signed against unsigned by value,
    /// never through a float. Any other mixed pair promotes to the dtype of PyTorch's `result_type`
    /// and compares there (an integer with a float, or F32 with F64, compares in the float dtype,
    /// the integer rounded to it first). A pair PyTorch's `promoteTypes` cannot form (`u16`, `u32`
    /// or `u64` beside another integer or Bool of the same rank class, or beside a dimensioned
    /// Bool) is a [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) error, and complex operands are
    /// refused.
    ///
    /// The result is [`Bool`](crate::Bool); `NaN < x` is false. Nondifferentiable. Applied through
    /// [`Tensor::lt`].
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
    /// Out-of-place broadcast less-than (`torch.lt`).
    ///
    /// The result is Bool; `NaN < x` is false. Complex operands are refused. Promotion rules are on
    /// [`Lt`](crate::ops::Lt).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn lt(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Lt, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
