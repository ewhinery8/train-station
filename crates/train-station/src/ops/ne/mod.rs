//! Out-of-place broadcast inequality. Matches `torch.ne` / `ne.Tensor`. Returns Bool.

use crate::error::TensorError;
use crate::operation::{Arity, DtypeDomain};
use crate::ops::shared::detached_operation::detached_operation;
use crate::ops::shared::predicate::{
    COMPARE_EDGES, COMPARE_SAVE, EQUALITY_DTYPES, PredicateInstall, infer_equality,
    install_predicate,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

detached_operation!(
    /// Out-of-place broadcast inequality. Matches `torch.ne` / `ne.Tensor` on F32, F64, F16, Bf16 and
    /// integer CPU tensors.
    ///
    /// Two F16 or two Bf16 operands compare as the exact IEEE values (`-0 != +0` is false, NaN unequal
    /// to everything, so `NaN != x` is true). A rank-zero integer or float operand against a
    /// dimensioned half promotes to that half; an integer or Bool against a half of either rank also compares in that half (each
    /// converting to it directly), and the two half formats promote to F32.
    ///
    /// Integers (Bool as a byte) of one dtype compare exactly by their own order, signed against
    /// unsigned by value, never through a float. A mixed pair promotes to the dtype of PyTorch's
    /// `result_type` (an integer with a float, or `F32` with `F64`, compares in the float dtype,
    /// the integer rounded to it first) and compares there. A pair PyTorch's `promoteTypes` cannot
    /// form (`u16`, `u32` or `u64` beside another integer or Bool of the same rank class, or beside a
    /// dimensioned Bool) is a [`crate::ErrorKind::Dtype`] error.
    ///
    /// `C64` and `C128` operands compare by both components as floats (NaN unequal to everything,
    /// `-0 == +0`); a real or integer operand promotes to the complex dtype first. `lt`, `le`, `gt`
    /// and `ge` still refuse complex.
    ///
    /// Result is [`crate::Bool`]. IEEE: `NaN != x` is true. Nondifferentiable.
    struct Ne,
    identity: NE,
    name: "ne",
    promotion: PairwiseComparison,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_equality(inputs)
);

pub use kernels::cpu::{NeCpuAvx2Kernel, NeCpuAvx512Kernel, NeCpuScalarKernel, NeCpuSseKernel};
pub use kernels::f64::{
    NeF64CpuAvx2Kernel, NeF64CpuAvx512Kernel, NeF64CpuScalarKernel, NeF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_ne_int;
pub use kernels::int::{NeIntCpuAvx2Kernel, NeIntCpuPortableKernel};

pub(crate) fn install_ne(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_predicate::<Ne, _>(
        builder,
        PredicateInstall {
            identity: NE,
            dtypes: DtypeDomain::OneOf(EQUALITY_DTYPES),
            input_arity: Arity::Exact(2),
            scalar_name: "ne_cpu_scalar",
            scalar: NeCpuScalarKernel,
            simd: |builder| {
                kernels::cpu::install_kernels(builder)?;
                kernels::f64::install_kernels(builder)?;
                crate::ops::shared::complex::compare::install::<true>(builder, NE, "ne_complex_cpu")
            },
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast inequality (`torch.ne` / `ne.Tensor`).
    ///
    /// IEEE NaN: `NaN != x` is true, including `NaN != NaN`. Result is Bool.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].
    pub fn ne(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Ne, &[other])
    }
}

mod kernels;
#[cfg(test)]
mod tests;
