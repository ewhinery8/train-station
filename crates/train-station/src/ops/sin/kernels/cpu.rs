use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::sin) struct SinBody;

impl UnaryBody for SinBody {
    const F64: bool = true;
    const COMPLEX: u8 = 35;
    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::trig_f64::sin_f64(input)
    }

    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::trig::sin_lanes(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::sin) struct SinVjpBody;

impl BinaryBody for SinVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 29;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::trig_f64::sin_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * cos(x)`: the cosine is rounded to half before the product.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        gy.mul(crate::ops::shared::lane_ops::round_lanes::<H, L>(
            crate::ops::shared::math::trig::cos_lanes(saved),
        ))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        gy.mul(crate::ops::shared::math::trig::cos_lanes(saved))
    }
}
