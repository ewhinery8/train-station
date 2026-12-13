//! Integer and Bool operands convert to F32 in the load, without temporary tensors.

use super::cpu::Atan2Body;
use crate::ops::atan2::ATAN2;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_portable_only;
use crate::ops::shared::lanes::{F32x1, Lanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::atan2) struct Atan2IntBody;

impl IntBody for Atan2IntBody {
    const OP: IntOp = IntOp::Promote;
    const OUTPUT: OutputKind = OutputKind::F32;
    type Output<T: IntElement> = f32;

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> f32 {
        f32::from_bits(
            Atan2Body
                .apply(F32x1::splat(left.to_f32()), F32x1::splat(right.to_f32()))
                .to_bits(),
        )
    }
}

integer_portable_only!(Atan2IntBody, ATAN2, "atan2", Atan2IntCpuPortableKernel);
