//! Integer `neg`: the body on the element type, portable and force-only SIMD kernels.

use crate::ops::neg::NEG;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;

/// `-x` modulo the width, so the signed minimum and every unsigned value wrap (ATen `neg`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::neg) struct NegIntBody;

impl IntBody for NegIntBody {
    const OP: IntOp = IntOp::Neg;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        T::ZERO.wrapping_sub(value)
    }
}

integer_candidates!(
    NegIntBody,
    NEG,
    "neg",
    NegIntCpuPortableKernel,
    NegIntCpuSseKernel,
    NegIntCpuAvx2Kernel
);
