//! Integer `bitwise_xor`: `left ^ right` on the bits of the operand dtype. Bool with Bool stays
//! Bool (the bytes are 0 or 1, and so is the result).

use crate::ops::bitwise_xor::BITWISE_XOR;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::bitwise_xor) struct BitwiseXorIntBody;

impl IntBody for BitwiseXorIntBody {
    const OP: IntOp = IntOp::Xor;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left ^ right
    }
}

integer_kernels!(
    BitwiseXorIntBody,
    BITWISE_XOR,
    "bitwise_xor",
    BitwiseXorIntCpuPortableKernel,
    BitwiseXorIntCpuAvx2Kernel
);
