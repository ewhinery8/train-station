//! Out-of-place broadcast bitwise OR (`torch.bitwise_or`).

use crate::dtype::BOOL_INTEGER_DTYPES;
use crate::error::TensorError;
use crate::operation::Arity;
use crate::ops::{
    shared::detached_operation::{DetachedInstall, detached_operation, install_detached},
    shared::int::engine::OutputKind,
    shared::int::infer::{Operands, infer_integer_pair},
    shared::operators::binary_operators,
    shared::predicate::{COMPARE_EDGES, COMPARE_SAVE},
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;

detached_operation!(
    /// Out-of-place broadcast bitwise OR (`torch.bitwise_or`, the `|` operator), on Bool and the
    /// ten integer dtypes.
    ///
    /// Mixed integer dtypes promote through
    /// [`Catalog::promoted_dtype`](crate::runtime::Catalog::promoted_dtype); a float operand is a
    /// `Dtype` error. Bool with Bool stays Bool. Nondifferentiable.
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
    /// Out-of-place broadcast bitwise OR (`torch.bitwise_or`).
    ///
    /// Defined for Bool and the integer dtypes; Bool with Bool stays Bool.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if an operand is not Bool or an integer, or
    /// the pair cannot be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU
    /// operand.
    pub fn bitwise_or(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(BitwiseOr, &[other])
    }

    /// In-place [`Tensor::bitwise_or`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::bitwise_and_`].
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
