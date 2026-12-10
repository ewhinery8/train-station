use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::exp) struct ExpBody;

impl UnaryBody for ExpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 11;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::exp::exp_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::exp_f64::exp_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::exp) struct ExpVjpBody;

impl BinaryBody for ExpVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 5;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, y: L) -> L {
        gy.mul(y)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, y: L) -> L {
        gy.mul(y)
    }
}
