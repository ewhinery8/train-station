//! Integer `div`: true division. Each operand converts to `f32` (round to nearest, ties to
//! even), then the `f32` quotient is the result. A zero divisor is no error: the quotient is the
//! IEEE one, `x / 0` is `+-inf` and `0 / 0` is NaN, as `torch.div` of integers gives. The
//! body is total, so the packed and strided loops of the total
//! bodies serve it.

use crate::ops::div::DIV;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::div) struct DivIntBody;

impl IntBody for DivIntBody {
    const OP: IntOp = IntOp::Div;
    const OUTPUT: OutputKind = OutputKind::F32;
    type Output<T: IntElement> = f32;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> f32 {
        left.to_f32() / right.to_f32()
    }
}

integer_kernels!(
    DivIntBody,
    DIV,
    "div",
    DivIntCpuPortableKernel,
    DivIntCpuAvx2Kernel
);
