//! Integer `relu`: the body on the element type, portable and force-only SIMD kernels.

use crate::ops::relu::RELU;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;

/// `max(x, 0)` (ATen `clamp_min(x, 0)`): an unsigned value is its own result.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::relu) struct ReluIntBody;

impl IntBody for ReluIntBody {
    const OP: IntOp = IntOp::Relu;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        if value < T::ZERO { T::ZERO } else { value }
    }
}

integer_candidates!(
    ReluIntBody,
    RELU,
    "relu",
    ReluIntCpuPortableKernel,
    ReluIntCpuSseKernel,
    ReluIntCpuAvx2Kernel
);
