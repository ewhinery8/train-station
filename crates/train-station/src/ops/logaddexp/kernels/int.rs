//! Integer and Bool superset: convert both operands to F32 in the load.

use super::cpu::LogAddExpBody;
use crate::ops::logaddexp::LOGADDEXP;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_portable_only;
use crate::ops::shared::lanes::{F32x1, Lanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::logaddexp) struct LogAddExpIntBody;

impl IntBody for LogAddExpIntBody {
    const OP: IntOp = IntOp::Promote;
    const OUTPUT: OutputKind = OutputKind::F32;
    type Output<T: IntElement> = f32;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> f32 {
        f32::from_bits(
            LogAddExpBody
                .apply(F32x1::splat(left.to_f32()), F32x1::splat(right.to_f32()))
                .to_bits(),
        )
    }
}

integer_portable_only!(
    LogAddExpIntBody,
    LOGADDEXP,
    "logaddexp",
    LogAddExpIntCpuPortableKernel
);
