//! Integer `shift_right`: `left >> count` at the width of the common dtype of the pair,
//! arithmetic for a signed type and logical for an unsigned one. A count below zero or at least the bit width gives
//! the sign fill (0, or -1 for a negative signed value), as in ATen; nothing is rejected.

use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shift_right::SHIFT_RIGHT;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::shift_right) struct ShiftRightIntBody;

impl IntBody for ShiftRightIntBody {
    const OP: IntOp = IntOp::ShiftRight;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left.shift_right_by(right)
    }
}

integer_kernels!(
    ShiftRightIntBody,
    SHIFT_RIGHT,
    "shift_right",
    ShiftRightIntCpuPortableKernel,
    ShiftRightIntCpuAvx2Kernel
);
