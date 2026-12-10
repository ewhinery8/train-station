use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::asin::one_minus_square;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::acos) struct AcosBody;

impl UnaryBody for AcosBody {
    const F64: bool = true;
    const COMPLEX: u8 = 48;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::asin::acos_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::inverse_f64::acos_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::acos) struct AcosVjpBody;

impl BinaryBody for AcosVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 39;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::inverse_f64::acos_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * -((-x * x + 1).rsqrt())`, each operation rounded to half.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::math::inverse_half::{rounded_rsqrt, rounded_square, rounded_sum};
        let radicand = rounded_sum::<H, L>(rounded_square::<H, L>(saved).neg(), 1.0);
        gy.mul(rounded_rsqrt::<H, L>(radicand).neg())
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        gy.neg().div(one_minus_square(saved).sqrt())
    }
}
