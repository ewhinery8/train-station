//! Out-of-place broadcast bitwise AND (`torch.bitwise_and`).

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
    /// Out-of-place broadcast bitwise AND (`torch.bitwise_and`, the `&` operator), on Bool and the
    /// ten integer dtypes.
    ///
    /// Mixed integer dtypes promote through
    /// [`Catalog::promoted_dtype`](crate::runtime::Catalog::promoted_dtype); a float operand is a
    /// `Dtype` error. Bool with Bool stays Bool. Nondifferentiable.
    struct BitwiseAnd,
    identity: BITWISE_AND,
    name: "bitwise_and",
    promotion: PairwiseShift,
    save: COMPARE_SAVE,
    edges: COMPARE_EDGES,
    infer: |inputs| infer_integer_pair("bitwise_and", inputs, (Operands::Pair, OutputKind::Input))
);

pub use kernels::int::{BitwiseAndIntCpuAvx2Kernel, BitwiseAndIntCpuPortableKernel};

pub(crate) fn install_bitwise_and(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_detached::<BitwiseAnd>(
        builder,
        DetachedInstall {
            identity: BITWISE_AND,
            dtypes: BOOL_INTEGER_DTYPES,
            input_arity: Arity::Exact(2),
            install_kernels: kernels::int::install_int_kernels,
        },
    )
}

impl Tensor {
    /// Out-of-place broadcast bitwise AND (`torch.bitwise_and`).
    ///
    /// Defined for Bool and the integer dtypes; Bool with Bool stays Bool.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if an operand is not Bool or an integer, or
    /// the pair cannot be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU
    /// operand.
    pub fn bitwise_and(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(BitwiseAnd, &[other])
    }

    /// In-place [`Tensor::bitwise_and`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::bitwise_and`], plus [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the result
    /// would expand `self` and [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result does not
    /// have `self`'s dtype. A failed call leaves `self` unchanged.
    pub fn bitwise_and_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.update_integer_inplace(("bitwise_and_", Tensor::bitwise_and), other)
    }
}

binary_operators!(
    BitAnd::bitand,
    BitAndAssign::bitand_assign,
    bitwise_and,
    bitwise_and_
);
