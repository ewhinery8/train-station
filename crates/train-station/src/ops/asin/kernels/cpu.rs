use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::asin::one_minus_square;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::asin) struct AsinBody;

impl UnaryBody for AsinBody {
    const F64: bool = true;
    const COMPLEX: u8 = 47;
    const VECTOR_UNROLL: usize = 4;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::asin::asin_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::inverse_f64::asin_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::asin) struct AsinVjpBody;

impl BinaryBody for AsinVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 38;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::inverse_f64::asin_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * (-x * x + 1).rsqrt()`: the product, the sum and the reciprocal root each round to half before the next operation.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::math::inverse_half::{rounded_rsqrt, rounded_square, rounded_sum};

        let radicand = rounded_sum::<H, L>(rounded_square::<H, L>(saved).neg(), 1.0);
        gy.mul(rounded_rsqrt::<H, L>(radicand))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        gy.div(one_minus_square(saved).sqrt())
    }
}
