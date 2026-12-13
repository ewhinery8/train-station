use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::log10) struct Log10Body;

impl UnaryBody for Log10Body {
    const F64: bool = true;
    const COMPLEX: u8 = 16;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::log::log10_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::log_f64::log10_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::log10) struct Log10VjpBody;

impl BinaryBody for Log10VjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 23;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, x: L) -> L {
        // Divide by ln(10) before x. `x * ln(10)` overflows to +inf at f32::MAX.
        gy.div(L::splat(core::f32::consts::LN_10)).div(x)
    }

    /// LibTorch computes `grad / (x * ln10)` as two half operations, so the product keeps its half
    /// rounding (and overflows to infinity above 28 450).
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, x: L) -> L {
        gy.div(crate::ops::shared::lane_ops::round_lanes::<H, L>(
            x.mul(L::splat(core::f32::consts::LN_10)),
        ))
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, x: L) -> L {
        gy.div(x.mul(L::splat(core::f64::consts::LN_10)))
    }
}
