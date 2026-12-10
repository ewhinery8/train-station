//! The integer body of a floating-point unary function: a Bool or an integer converts to F32 in
//! the load and the function's F32 body runs on the converted value, so the call reads the
//! integer element once and writes the F32 result with no cast pass and no temporary.

use std::marker::PhantomData;

use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::lanes::{F32x1, Lanes};

/// `B` applied to the F32 value of an integer element (round to nearest, ties to even; infinity
/// beyond the F32 range). One rounding in the conversion and the body's own single rounding, as
/// ATen's promotion to the default float dtype followed by the F32 function.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PromotedBody<B>(PhantomData<B>);

impl<B: UnaryBody + Default> IntBody for PromotedBody<B> {
    const OP: IntOp = IntOp::Promote;
    const OUTPUT: OutputKind = OutputKind::F32;
    type Output<T: IntElement> = f32;
    const UNARY: bool = true;

    #[inline(always)]
    fn apply<T: IntElement>(self, input: T, _unused: T) -> f32 {
        let converted = F32x1::splat(input.to_f32());
        f32::from_bits(B::default().apply(converted).to_bits())
    }
}
