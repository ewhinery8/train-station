//! Out-of-place broadcast integer shift right.

use crate::dtype::INTEGER_DTYPES;
use crate::error::TensorError;
use crate::operation::Arity;
use crate::ops::shared::detached_operation::{
    DetachedInstall, detached_operation, install_detached,
};
use crate::ops::shared::int::engine::OutputKind;
use crate::ops::shared::int::infer::{Operands, infer_integer_pair};
use crate::ops::shared::operators::binary_operators;
use crate::ops::shared::predicate::{COMPARE_EDGES, COMPARE_SAVE};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;

detached_operation!(
    /// Out-of-place broadcast integer shift right (`torch.bitwise_right_shift`, the `>>` operator)
    /// on the ten integer dtypes.
    ///
    /// Operands of different integer dtypes promote by PyTorch's integer promotion
    /// (`i8 >> i32` is `i32`), and a rank-zero operand does not outrank a dimensioned one inside
    /// its category (the dimensioned dtype wins and the rank-zero operand wraps into it). A pair
    /// with no promoted dtype (`u128` with a signed integer), a pair PyTorch cannot promote (an
    /// unsigned 16-, 32- or 64-bit integer beside another dtype of its rank class, `i32 >> u16`)
    /// and a float operand are [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) errors. The result has
    /// the promoted dtype, and the right shift is arithmetic when that dtype is signed (`u8 >> i8`
    /// is an `i16` shift of the widened value) and logical when it is unsigned. A count below zero
    /// or at least the bit width of the result gives the sign fill, as in ATen (`rshift_kernel`): 0
    /// for an unsigned or non-negative value and -1 for a negative signed one; no count is an
    /// error. Two Bool operands are not a shift operand pair. Nondifferentiable.
    struct ShiftRight,
    identity: SHIFT_RIGHT,
    name: "shift_right",
    promotion: PairwiseShift,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_integer_pair("shift_right", inputs, (Operands::Pair, OutputKind::Input))
);

pub use kernels::int::{ShiftRightIntCpuAvx2Kernel, ShiftRightIntCpuPortableKernel};

pub(crate) fn install_shift_right(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_detached::<ShiftRight>(
        builder,
        DetachedInstall {
            identity: SHIFT_RIGHT,
            dtypes: INTEGER_DTYPES,
            input_arity: Arity::Exact(2),
            install_kernels: kernels::int::install_int_kernels,
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast integer shift right (`torch.bitwise_right_shift`).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if an operand is not an integer, or the pair
    /// cannot be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU operand.
    pub fn shift_right(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(ShiftRight, &[other])
    }

    /// In-place [`Tensor::shift_right`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::shift_right`], plus [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the
    /// result would expand `self` and [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result
    /// does not have `self`'s dtype. A failed call leaves `self` unchanged.
    pub fn shift_right_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.update_integer_inplace(("shift_right_", Tensor::shift_right), other)
    }
}

binary_operators!(Shr::shr, ShrAssign::shr_assign, shift_right, shift_right_);
