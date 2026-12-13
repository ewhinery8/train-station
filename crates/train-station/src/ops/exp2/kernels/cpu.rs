use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::exp2) struct Exp2Body;

impl UnaryBody for Exp2Body {
    const F64: bool = true;
    const COMPLEX: u8 = 12;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::exp::exp2_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::exp_f64::exp2_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::exp2) struct Exp2VjpBody;

impl BinaryBody for Exp2VjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 20;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, y: L) -> L {
        gy.mul(y).mul(L::splat(core::f32::consts::LN_2))
    }

    /// LibTorch computes `(grad * result) * ln2` as two half operations, so the first product
    /// keeps its half rounding (a large seed overflows there).
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, y: L) -> L {
        crate::ops::shared::lane_ops::round_lanes::<H, L>(gy.mul(y))
            .mul(L::splat(core::f32::consts::LN_2))
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, y: L) -> L {
        gy.mul(y).mul(L::splat(core::f64::consts::LN_2))
    }
}
