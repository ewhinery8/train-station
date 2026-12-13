//! Integer `bitwise_not`: `!x` on the bits of the dtype; on a Bool the logical negation
//! (`x ^ 1`, so the byte stays 0 or 1).

use crate::ops::bitwise_not::BITWISE_NOT;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::bitwise_not) struct BitwiseNotIntBody {
    bool_input: bool,
}

impl IntBody for BitwiseNotIntBody {
    const OP: IntOp = IntOp::Not;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn for_input(bool_input: bool) -> Self {
        Self { bool_input }
    }

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        // A Bool flips its one bit; any other dtype flips them all.
        value ^ if self.bool_input { T::ONE } else { !T::ZERO }
    }
}

integer_kernels!(
    BitwiseNotIntBody,
    BITWISE_NOT,
    "bitwise_not",
    BitwiseNotIntCpuPortableKernel,
    BitwiseNotIntCpuAvx2Kernel
);
