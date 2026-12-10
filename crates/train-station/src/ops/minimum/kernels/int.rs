//! Exact integer and Bool minimum, including the 128-bit workspace supersets.

use crate::ops::minimum::MINIMUM;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::minimum) struct MinimumIntBody;

impl IntBody for MinimumIntBody {
    const OP: IntOp = IntOp::Minimum;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left.min(right)
    }
}

integer_candidates!(
    MinimumIntBody,
    MINIMUM,
    "minimum",
    MinimumIntCpuPortableKernel,
    MinimumIntCpuSseKernel,
    MinimumIntCpuAvx2Kernel
);
