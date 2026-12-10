//! Exact integer and Bool maximum, including the 128-bit workspace supersets.

use crate::ops::maximum::MAXIMUM;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::maximum) struct MaximumIntBody;

impl IntBody for MaximumIntBody {
    const OP: IntOp = IntOp::Maximum;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        left.max(right)
    }
}

integer_candidates!(
    MaximumIntBody,
    MAXIMUM,
    "maximum",
    MaximumIntCpuPortableKernel,
    MaximumIntCpuSseKernel,
    MaximumIntCpuAvx2Kernel
);
