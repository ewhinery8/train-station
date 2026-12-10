use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::sqrt) struct SqrtBody;

impl UnaryBody for SqrtBody {
    const F64: bool = true;
    const COMPLEX: u8 = 32;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input.sqrt()
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        <L as WideLanes>::sqrt(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::sqrt) struct SqrtVjpBody;

impl BinaryBody for SqrtVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 26;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, y: L) -> L {
        gy.div(y.mul(L::splat(2.0)))
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, y: L) -> L {
        gy.div(y.mul(L::splat(2.0)))
    }
}
