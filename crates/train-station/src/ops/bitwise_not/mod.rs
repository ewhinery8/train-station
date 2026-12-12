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
    /// Out-of-place bitwise NOT (`torch.bitwise_not`).
    ///
    /// Every bit of an integer flips; a Bool is logically negated.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for a dtype other than Bool or an integer;
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
    pub fn bitwise_not(&self) -> Result<Self, TensorError> {
        self.apply(BitwiseNot)
    }

    /// In-place [`Tensor::bitwise_not`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::bitwise_not`]. A failed call leaves `self` unchanged.
    pub fn bitwise_not_(&mut self) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.bitwise_not()?;
        self.commit_snapshot("bitwise_not_", result)
    }
}

impl std::ops::Not for &Tensor {
    type Output = Tensor;
    /// Calls [`Tensor::bitwise_not`](crate::Tensor::bitwise_not).
    ///
    /// # Panics
    ///
    /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if the
    /// call fails.
    #[inline]
    #[track_caller]
    fn not(self) -> Tensor {
        match self.bitwise_not() {
            Ok(result) => result,
            Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
        }
    }
}

impl std::ops::Not for Tensor {
    type Output = Tensor;
    /// Calls [`Tensor::bitwise_not`](crate::Tensor::bitwise_not).
    ///
    /// # Panics
    ///
    /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if the
    /// call fails.
    #[inline]
    #[track_caller]
    fn not(self) -> Tensor {
        match self.bitwise_not() {
            Ok(result) => result,
            Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
        }
    }
}
