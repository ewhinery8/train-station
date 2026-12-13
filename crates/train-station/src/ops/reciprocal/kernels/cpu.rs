use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::reciprocal) struct ReciprocalBody;

impl UnaryBody for ReciprocalBody {
    const F64: bool = true;
    const COMPLEX: u8 = 34;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        L::splat(1.0).div(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::root_f64::reciprocal_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::reciprocal) struct ReciprocalVjpBody;

impl BinaryBody for ReciprocalVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 28;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, x: L) -> L {
        crate::ops::shared::math::root_f64::reciprocal_vjp_f64(gy, x)
    }

    /// ATen's half composition `-grad * (result * result)`: the result and its square keep
    /// their half rounding (an overflowing square against a zero seed is NaN).
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, x: L) -> L {
        use crate::ops::shared::lane_ops::round_lanes;

        let root = round_lanes::<H, L>(L::splat(1.0).div(x));
        gy.neg().mul(round_lanes::<H, L>(root.mul(root)))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, x: L) -> L {
        // Two divisions avoid squaring either a large input or a rounded reciprocal in the normal
        // range; where ATen's `-g * (r * r)` with `r = 1 / x` overflows to `inf` (below 1.8e-19:
        // a zero seed gives NaN) or flushes to zero/denormal (above 1e19), its product decides the
        // class and the signed zero. The divisions alone would give 0 for a zero seed at a tiny
        // input where ATen gives NaN.
        let accurate = gy.div(x).div(x).neg();
        let root = L::splat(1.0).div(x);
        let square = root.mul(root);
        let aten = gy.neg().mul(square);
        let low = L::select(square.cmplt(L::splat(f32::MIN_POSITIVE)), aten, accurate);
        L::select(square.cmpgt(L::splat(f32::MAX)), aten, low)
    }
}
