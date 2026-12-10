//! Integer `square`: the body on the element type, portable and force-only SIMD kernels.

use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;
use crate::ops::square::SQUARE;

/// `x * x` modulo the width (ATen `square` is `pow(x, 2)`, an integer product that wraps).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::square) struct SquareIntBody;

impl IntBody for SquareIntBody {
    const OP: IntOp = IntOp::Square;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        value.wrapping_mul(value)
    }
}

integer_candidates!(
    SquareIntBody,
    SQUARE,
    "square",
    SquareIntCpuPortableKernel,
    SquareIntCpuSseKernel,
    SquareIntCpuAvx2Kernel
);
