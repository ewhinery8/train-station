//! Out-of-place broadcast bitwise OR (`torch.bitwise_or`).

use crate::dtype::BOOL_INTEGER_DTYPES;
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
    /// Out-of-place broadcast bitwise OR (`torch.bitwise_or`, the `|` operator), on Bool and the
    /// ten integer dtypes.
    ///
    /// Mixed integer dtypes promote through the catalog table; a float operand is a `Dtype`
    /// error. Bool with Bool stays Bool. Nondifferentiable.
    struct BitwiseOr,
    identity: BITWISE_OR,
    name: "bitwise_or",
    promotion: PairwiseShift,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_integer_pair("bitwise_or", inputs, (Operands::Pair, OutputKind::Input))
);

pub use kernels::int::{BitwiseOrIntCpuAvx2Kernel, BitwiseOrIntCpuPortableKernel};

pub(crate) fn install_bitwise_or(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_detached::<BitwiseOr>(
        builder,
        DetachedInstall {
            identity: BITWISE_OR,
            dtypes: BOOL_INTEGER_DTYPES,
            input_arity: Arity::Exact(2),
            install_kernels: kernels::int::install_int_kernels,
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast `bitwise_or`.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`] or [`crate::ErrorKind::Shape`].
    pub fn bitwise_or(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(BitwiseOr, &[other])
    }

    /// Snapshot in-place `bitwise_or`. `other` may broadcast; this handle never expands.
    ///
    /// A failed call leaves the previous handle unchanged.
    ///
    /// # Errors
    ///
    /// As [`Tensor::bitwise_or`], and [`crate::ErrorKind::Dtype`] if the result would not have this
    /// tensor's dtype.
    pub fn bitwise_or_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.update_integer_inplace(("bitwise_or_", Tensor::bitwise_or), other)
    }
}

binary_operators!(
    BitOr::bitor,
    BitOrAssign::bitor_assign,
    bitwise_or,
    bitwise_or_
);
