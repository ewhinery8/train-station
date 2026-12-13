//! Out-of-place broadcast integer shift left.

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
    /// Out-of-place broadcast integer shift left (`torch.bitwise_left_shift`, the `<<` operator)
    /// on the ten integer dtypes.
    ///
    /// Operands of different integer dtypes promote by PyTorch's integer promotion
    /// (`i8 << i32` is `i32`), and a rank-zero operand does not outrank a dimensioned one inside
    /// its category (the dimensioned dtype wins and the rank-zero operand wraps into it). A pair
    /// with no promoted dtype (`u128` with a signed integer), a pair PyTorch cannot promote (an
    /// unsigned 16-, 32- or 64-bit integer beside another dtype of its rank class, `i32 << u16`)
    /// and a float operand are [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) errors. The result has
    /// the promoted dtype. Bits shifted out are lost (modular at the width of the result). A count
    /// below zero or at least the bit width of the result gives 0, as in ATen (`lshift_kernel`); no
    /// count is an error. Two Bool operands are not a shift operand pair. Nondifferentiable.
    struct ShiftLeft,
    identity: SHIFT_LEFT,
    name: "shift_left",
    promotion: PairwiseShift,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_integer_pair("shift_left", inputs, (Operands::Pair, OutputKind::Input))
);

pub use kernels::int::{ShiftLeftIntCpuAvx2Kernel, ShiftLeftIntCpuPortableKernel};

pub(crate) fn install_shift_left(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_detached::<ShiftLeft>(
        builder,
        DetachedInstall {
            identity: SHIFT_LEFT,
            dtypes: INTEGER_DTYPES,
            input_arity: Arity::Exact(2),
            install_kernels: kernels::int::install_int_kernels,
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast integer shift left (`torch.bitwise_left_shift`).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if an operand is not an integer, or the pair
    /// cannot be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU operand.
    pub fn shift_left(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(ShiftLeft, &[other])
    }

    /// In-place [`Tensor::shift_left`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::shift_left`], plus [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the result
    /// would expand `self` and [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result does not
    /// have `self`'s dtype. A failed call leaves `self` unchanged.
    pub fn shift_left_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.update_integer_inplace(("shift_left_", Tensor::shift_left), other)
    }
}

binary_operators!(Shl::shl, ShlAssign::shl_assign, shift_left, shift_left_);
