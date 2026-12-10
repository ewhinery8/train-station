use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::expm1) struct Expm1Body;

impl UnaryBody for Expm1Body {
    const F64: bool = true;
    const COMPLEX: u8 = 13;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::exp::expm1_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::exp_f64::expm1_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::expm1) struct Expm1VjpBody;

impl BinaryBody for Expm1VjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 21;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, y: L) -> L {
        gy.mul(y.add(L::splat(1.0)))
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, y: L) -> L {
        gy.mul(y.add(L::splat(1.0)))
    }
}
