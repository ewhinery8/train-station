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
    /// Out-of-place broadcast integer shift left (the `<<` operator), on the ten integer dtypes.
    ///
    /// Operands of different integer dtypes promote through the catalog table, as in PyTorch
    /// (`i8 << i32` is `i32`), and a rank-zero operand does not outrank a dimensioned one inside
    /// its category (the dimensioned dtype wins and the rank-zero operand wraps into it). A pair
    /// with no table result (`u128` with a signed integer), a pair PyTorch cannot promote (an
    /// unsigned 16-, 32- or 64-bit integer beside another dtype of its rank class, `i32 << u16`)
    /// and a float operand are `Dtype` errors. The result has the promoted dtype. Bits shifted out
    /// are lost (modular at the width of the result). A count below zero or at least the bit width
    /// of the result gives 0, as in ATen (`lshift_kernel`); no count is an error. Two Bool operands
    /// are not a shift operand pair. Nondifferentiable.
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
    /// Out-of-place broadcast `shift_left`.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`] or [`crate::ErrorKind::Shape`].
    pub fn shift_left(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(ShiftLeft, &[other])
    }

    /// Snapshot in-place `shift_left`. `other` may broadcast; this handle never expands.
    ///
    /// A failed call leaves the previous handle unchanged.
    ///
    /// # Errors
    ///
    /// As [`Tensor::shift_left`], and [`crate::ErrorKind::Dtype`] if the result would not have this
    /// tensor's dtype.
    pub fn shift_left_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.update_integer_inplace(("shift_left_", Tensor::shift_left), other)
    }
}

binary_operators!(Shl::shl, ShlAssign::shl_assign, shift_left, shift_left_);
