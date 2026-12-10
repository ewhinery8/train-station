use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::cosh) struct CoshBody;

impl UnaryBody for CoshBody {
    const F64: bool = true;
    const COMPLEX: u8 = 51;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper::cosh_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper_f64::cosh_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::cosh) struct CoshVjpBody;

impl BinaryBody for CoshVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 42;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper_f64::cosh_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * x.sinh()`: the hyperbolic sine rounds to half before the product.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::lane_ops::round_lanes;
        gy.mul(round_lanes::<H, L>(
            crate::ops::shared::math::hyper::sinh_lanes(saved),
        ))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper::sinh_seeded_lanes(gy, saved)
    }
}
