//! Out-of-place broadcast greater-than. Matches `torch.gt` / `gt.Tensor`. Returns Bool.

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
    /// Out-of-place broadcast greater-than (`torch.gt`) on F32, F64, F16, BF16 and the integer
    /// dtypes.
    ///
    /// Halves compare as exact IEEE values (`+0 > -0` is false, a NaN operand gives false). An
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
    /// The result is [`Bool`](crate::Bool); `NaN > x` is false. Nondifferentiable. Applied through
    /// [`Tensor::gt`].
    struct Gt,
    identity: GT,
    name: "gt",
    promotion: PairwiseComparison,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_compare_with_half(inputs)
);

pub use kernels::cpu::{GtCpuAvx2Kernel, GtCpuAvx512Kernel, GtCpuScalarKernel, GtCpuSseKernel};
pub use kernels::f64::{
    GtF64CpuAvx2Kernel, GtF64CpuAvx512Kernel, GtF64CpuScalarKernel, GtF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_gt_int;
pub use kernels::int::{GtIntCpuAvx2Kernel, GtIntCpuPortableKernel};

pub(crate) fn install_gt(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<Gt, _>(
        builder,
        PredicateInstall {
            identity: GT,
            dtypes: DtypeDomain::OneOf(HALF_COMPARE_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "gt_cpu_scalar",
            scalar: GtCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                kernels::f64::install_kernels(builder)
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast greater-than (`torch.gt`).
    ///
    /// The result is Bool; `NaN > x` is false. Complex operands are refused. Promotion rules are on
    /// [`Gt`](crate::ops::Gt).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn gt(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Gt, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
