use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::cos) struct CosBody;

impl UnaryBody for CosBody {
    const F64: bool = true;
    const COMPLEX: u8 = 36;
    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::trig_f64::cos_f64(input)
    }

    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::trig::cos_lanes(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::cos) struct CosVjpBody;

impl BinaryBody for CosVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 30;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::trig_f64::cos_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * -sin(x)`: the negated sine is rounded to half first.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        gy.mul(crate::ops::shared::lane_ops::round_lanes::<H, L>(
            crate::ops::shared::math::trig::sin_lanes(saved).neg(),
        ))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        gy.mul(crate::ops::shared::math::trig::sin_lanes(saved).neg())
    }
}
