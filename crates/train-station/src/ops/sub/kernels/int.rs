//! Integer `sub`: modular at the result width, identical in debug and release. Two Bool
//! operands never reach it (inference refuses them).

use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::sub::SUB;

/// `left sub right` modulo 2^bits, never through a float.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::sub) struct SubIntBody;

impl IntBody for SubIntBody {
    const OP: IntOp = IntOp::Sub;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left.wrapping_sub(right)
    }
}

integer_kernels!(
    SubIntBody,
    SUB,
    "sub",
    SubIntCpuPortableKernel,
    SubIntCpuAvx2Kernel
);
