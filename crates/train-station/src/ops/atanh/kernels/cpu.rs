use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::asin::one_minus_square;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::atanh) struct AtanhBody;

impl UnaryBody for AtanhBody {
    const F64: bool = true;
    const COMPLEX: u8 = 55;
    const VECTOR_UNROLL: usize = 4;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper::atanh_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper_f64::atanh_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::atanh) struct AtanhVjpBody;

impl BinaryBody for AtanhVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 46;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper_f64::atanh_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * 1 / (1 - x.pow(2))`, each operation rounded to half.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::lane_ops::round_lanes;
        use crate::ops::shared::math::inverse_half::rounded_square;

        gy.div(round_lanes::<H, L>(
            L::splat(1.0).sub(rounded_square::<H, L>(saved)),
        ))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        gy.div(one_minus_square(saved))
    }
}
