//! The scalar operand as a splat on the binary bodies.
//!
//! Every method is inlined into the ISA-gated driver: a body compiled apart from it has
//! none of its target features, and each of its vector operations becomes a call.

use crate::dtype::Half;
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;

#[derive(Clone, Copy)]
pub(super) struct SplatF32<B> {
    pub(super) body: B,
    pub(super) value: f32,
}

impl<B: BinaryBody> UnaryBody for SplatF32<B> {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        self.body.apply(input, L::splat(self.value))
    }

    #[inline(always)]
    fn apply_half<H: Half, L: Lanes>(self, input: L) -> L {
        self.body.apply_half::<H, L>(input, L::splat(self.value))
    }
}

#[derive(Clone, Copy)]
pub(super) struct SplatF64<B> {
    pub(super) body: B,
    pub(super) value: f64,
}

impl<B: BinaryBody> UnaryBody for SplatF64<B> {
    const F64: bool = true;

    fn apply<L: Lanes>(self, input: L) -> L {
        let _ = (self, input);
        unreachable!("f64 splat runs through apply_f64")
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + crate::ops::shared::lanes::WideLanes>(
        self,
        input: L,
    ) -> L {
        self.body
            .apply_f64(input, <L as LaneOps>::splat(self.value))
    }
}
