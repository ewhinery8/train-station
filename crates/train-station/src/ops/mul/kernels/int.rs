//! Integer `mul`: modular at the result width, identical in debug and release. Two Bool
//! operands give Bool: the bytes are 0 or 1, so the product is the logical and.

use crate::ops::mul::MUL;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;

/// `left mul right` modulo 2^bits, never through a float.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::mul) struct MulIntBody;

impl IntBody for MulIntBody {
    const OP: IntOp = IntOp::Mul;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left.wrapping_mul(right)
    }
}

integer_kernels!(
    MulIntBody,
    MUL,
    "mul",
    MulIntCpuPortableKernel,
    MulIntCpuAvx2Kernel
);
