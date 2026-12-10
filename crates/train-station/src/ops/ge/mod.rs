//! Out-of-place broadcast greater-or-equal. Matches `torch.ge` / `ge.Tensor`. Returns Bool.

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
    /// Out-of-place broadcast greater-or-equal. Matches `torch.ge` / `ge.Tensor` on F32, F64, F16, Bf16
    /// and integer CPU tensors.
    ///
    /// Two F16 or two Bf16 operands compare as the exact IEEE values (`+0 >= -0` is true, any NaN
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
    /// Result is [`crate::Bool`]. IEEE: `NaN >= x is false`. Nondifferentiable.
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
    /// Out-of-place broadcast greater-or-equal (`torch.ge` / `ge.Tensor`).
    ///
    /// IEEE NaN: `NaN >= x is false`. Result is Bool.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].
    pub fn ge(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Ge, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
