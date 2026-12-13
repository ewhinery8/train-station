//! Integer `bitwise_or`: `left | right` on the bits of the operand dtype. Bool with Bool stays
//! Bool (the bytes are 0 or 1, and so is the result).

use crate::ops::bitwise_or::BITWISE_OR;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::bitwise_or) struct BitwiseOrIntBody;

impl IntBody for BitwiseOrIntBody {
    const OP: IntOp = IntOp::Or;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left | right
    }
}

integer_kernels!(
    BitwiseOrIntBody,
    BITWISE_OR,
    "bitwise_or",
    BitwiseOrIntCpuPortableKernel,
    BitwiseOrIntCpuAvx2Kernel
);
