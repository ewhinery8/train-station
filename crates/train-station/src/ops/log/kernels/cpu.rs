use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::log) struct LogBody;

impl UnaryBody for LogBody {
    const F64: bool = true;
    const COMPLEX: u8 = 14;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::log::log_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::log_f64::log_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::log) struct LogVjpBody;

impl BinaryBody for LogVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 25;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, x: L) -> L {
        gy.div(x)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, x: L) -> L {
        gy.div(x)
    }
}
