//! Integer `shift_left`: `left << count` at the width of the common dtype of the pair. A count below zero or at
//! least the bit width gives 0, as in ATen; nothing is rejected.

use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shift_left::SHIFT_LEFT;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::shift_left) struct ShiftLeftIntBody;

impl IntBody for ShiftLeftIntBody {
    const OP: IntOp = IntOp::ShiftLeft;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left.shift_left_by(right)
    }
}

integer_kernels!(
    ShiftLeftIntBody,
    SHIFT_LEFT,
    "shift_left",
    ShiftLeftIntCpuPortableKernel,
    ShiftLeftIntCpuAvx2Kernel
);
