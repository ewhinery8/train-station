//! Out-of-place broadcast greater-or-equal. Matches `torch.ge` / `ge.Tensor`. Returns Bool.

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
    /// Out-of-place broadcast greater-or-equal (`torch.ge`) on F32, F64, F16, BF16 and the integer
    /// dtypes.
    ///
    /// Halves compare as exact IEEE values (`+0 >= -0` is true, a NaN operand gives false). An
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
    /// The result is [`Bool`](crate::Bool); `NaN >= x` is false. Nondifferentiable. Applied through
    /// [`Tensor::ge`].
    struct Ge,
    identity: GE,
    name: "ge",
    promotion: PairwiseComparison,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_compare_with_half(inputs)
);

pub use kernels::cpu::{GeCpuAvx2Kernel, GeCpuAvx512Kernel, GeCpuScalarKernel, GeCpuSseKernel};
pub use kernels::f64::{
    GeF64CpuAvx2Kernel, GeF64CpuAvx512Kernel, GeF64CpuScalarKernel, GeF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_ge_int;
pub use kernels::int::{GeIntCpuAvx2Kernel, GeIntCpuPortableKernel};

pub(crate) fn install_ge(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<Ge, _>(
        builder,
        PredicateInstall {
            identity: GE,
            dtypes: DtypeDomain::OneOf(HALF_COMPARE_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "ge_cpu_scalar",
            scalar: GeCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                kernels::f64::install_kernels(builder)
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast greater-or-equal (`torch.ge`).
    ///
    /// The result is Bool; `NaN >= x` is false. Complex operands are refused. Promotion rules are
    /// on [`Ge`](crate::ops::Ge).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn ge(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Ge, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
