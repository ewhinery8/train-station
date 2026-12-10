//! Out-of-place bitwise NOT (`torch.bitwise_not`).

use crate::dtype::BOOL_INTEGER_DTYPES;
use crate::error::TensorError;
use crate::operation::Arity;
use crate::ops::shared::detached_operation::{
    DetachedInstall, detached_operation, install_detached,
};
use crate::ops::shared::int::infer::infer_integer_unary;
use crate::ops::shared::predicate::{UNARY_EDGES, UNARY_SAVE};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;

detached_operation!(
    /// Out-of-place bitwise NOT (`torch.bitwise_not`, the `!` operator) on Bool and the ten
    /// integer dtypes: every bit of an integer flips; a Bool is the logical negation. A float is a
    /// `Dtype` error. Nondifferentiable.
    struct BitwiseNot,
    identity: BITWISE_NOT,
    name: "bitwise_not",
    save: UNARY_SAVE,
    edges: UNARY_EDGES,
    infer: |inputs| infer_integer_unary("bitwise_not", inputs)
);

pub use kernels::int::{BitwiseNotIntCpuAvx2Kernel, BitwiseNotIntCpuPortableKernel};

pub(crate) fn install_bitwise_not(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_detached::<BitwiseNot>(
        builder,
        DetachedInstall {
            identity: BITWISE_NOT,
            dtypes: BOOL_INTEGER_DTYPES,
            input_arity: Arity::Exact(1),
            install_kernels: kernels::int::install_int_kernels,
        },
    )
}

impl Tensor {
    /// Out-of-place bitwise NOT.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`] or [`crate::ErrorKind::Shape`].
    pub fn bitwise_not(&self) -> Result<Self, TensorError> {
        self.apply(BitwiseNot)
    }

    /// Snapshot in-place bitwise NOT. A failed call leaves the previous handle unchanged.
    ///
    /// # Errors
    ///
    /// As [`Tensor::bitwise_not`].
    pub fn bitwise_not_(&mut self) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.bitwise_not()?;
        self.commit_snapshot("bitwise_not_", result)
    }
}

impl std::ops::Not for &Tensor {
    type Output = Tensor;
    /// # Panics
    ///
    /// Panics at the caller with the `TensorError` kind and message when bitwise NOT fails.
    #[inline]
    #[track_caller]
    fn not(self) -> Tensor {
        match self.bitwise_not() {
            Ok(result) => result,
            Err(error) => panic!("{:?}: {error}", error.kind()),
        }
    }
}

impl std::ops::Not for Tensor {
    type Output = Tensor;
    /// # Panics
    ///
    /// Panics at the caller with the `TensorError` kind and message when bitwise NOT fails.
    #[inline]
    #[track_caller]
    fn not(self) -> Tensor {
        match self.bitwise_not() {
            Ok(result) => result,
            Err(error) => panic!("{:?}: {error}", error.kind()),
        }
    }
}
