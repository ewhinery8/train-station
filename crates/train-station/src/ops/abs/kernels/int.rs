//! Integer `abs`: the body on the element type, portable and force-only SIMD kernels.

use crate::ops::abs::ABS;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;

/// `|x|` with two's-complement wrap: the signed minimum stays the minimum, an unsigned value is
/// its own magnitude (ATen `abs` on integers).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::abs) struct AbsIntBody;

impl IntBody for AbsIntBody {
    const OP: IntOp = IntOp::Abs;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        if T::SIGNED && value < T::ZERO {
            T::ZERO.wrapping_sub(value)
        } else {
            value
        }
    }
}

integer_candidates!(
    AbsIntBody,
    ABS,
    "abs",
    AbsIntCpuPortableKernel,
    AbsIntCpuSseKernel,
    AbsIntCpuAvx2Kernel
);
