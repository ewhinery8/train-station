//! Out-of-place broadcast equality. Matches `torch.eq` / `eq.Tensor`. Returns Bool.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::{
    shared::detached_operation::detached_operation,
    shared::predicate::{
        COMPARE_EDGES, COMPARE_SAVE, EQUALITY_DTYPES, PredicateInstall, infer_equality,
        install_predicate,
    },
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

detached_operation!(
    /// Out-of-place broadcast equality (`torch.eq`) on F32, F64, F16, BF16, complex and integer
    /// dtypes.
    ///
    /// Halves compare as exact IEEE values (`-0 == +0`, NaN unequal to everything). An integer or
    /// Bool operand against a half, and a rank-zero operand of any real dtype against a
    /// dimensioned half, compare in that half; the two half formats promote to F32.
    ///
    /// Integers of one dtype compare exactly by their own order, signed against unsigned by value,
    /// never through a float. Any other mixed pair promotes to the dtype of PyTorch's `result_type`
    /// and compares there (an integer with a float, or F32 with F64, compares in the float dtype,
    /// the integer rounded to it first). A pair PyTorch's `promoteTypes` cannot form (`u16`, `u32`
    /// or `u64` beside another integer or Bool of the same rank class, or beside a dimensioned
    /// Bool) is a [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) error.
    ///
    /// Complex operands compare by both components as floats (NaN unequal to everything,
    /// `-0 == +0`); a real or integer operand promotes to the complex dtype first.
    ///
    /// The result is [`Bool`](crate::Bool); `NaN == x` is false. Nondifferentiable. Applied through
    /// [`Tensor::eq`].
    struct Eq,
    identity: EQ,
    name: "eq",
    promotion: PairwiseComparison,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_equality(inputs)
);

pub use kernels::cpu::{EqCpuAvx2Kernel, EqCpuAvx512Kernel, EqCpuScalarKernel, EqCpuSseKernel};
pub use kernels::f64::{
    EqF64CpuAvx2Kernel, EqF64CpuAvx512Kernel, EqF64CpuScalarKernel, EqF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_eq_int;
pub use kernels::int::{EqIntCpuAvx2Kernel, EqIntCpuPortableKernel};

pub(crate) fn install_eq(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<Eq, _>(
        builder,
        PredicateInstall {
            identity: EQ,
            dtypes: DtypeDomain::OneOf(EQUALITY_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "eq_cpu_scalar",
            scalar: EqCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                kernels::f64::install_kernels(builder)?;
                crate::ops::shared::complex::compare::install::<false>(
                    builder,
                    EQ,
                    "eq_complex_cpu",
                )
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast equality (`torch.eq`).
    ///
    /// The result is Bool; `NaN == x` is false, including `NaN == NaN`. Promotion rules are on
    /// [`Eq`](crate::ops::Eq).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn eq(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Eq, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
