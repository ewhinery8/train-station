use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::log1p) struct Log1pBody;

impl UnaryBody for Log1pBody {
    const F64: bool = true;
    const COMPLEX: u8 = 17;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::log::log1p_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::log_f64::log1p_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::log1p) struct Log1pVjpBody;

impl BinaryBody for Log1pVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 24;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, x: L) -> L {
        gy.div(L::splat(1.0).add(x))
    }

    /// LibTorch computes `grad / (x + 1)` as two half operations, so the sum keeps its half
    /// rounding.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, x: L) -> L {
        gy.div(crate::ops::shared::lane_ops::round_lanes::<H, L>(
            L::splat(1.0).add(x),
        ))
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, x: L) -> L {
        gy.div(L::splat(1.0).add(x))
    }
}
