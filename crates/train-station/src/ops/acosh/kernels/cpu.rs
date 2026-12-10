use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::asin::square_minus_one;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::acosh) struct AcoshBody;

impl UnaryBody for AcoshBody {
    const F64: bool = true;
    const COMPLEX: u8 = 54;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper::acosh_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper_f64::acosh_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::acosh) struct AcoshVjpBody;

impl BinaryBody for AcoshVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 45;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper_f64::acosh_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * (x * x - 1).rsqrt()`, each operation rounded to half.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::math::inverse_half::{rounded_rsqrt, rounded_square, rounded_sum};
        gy.mul(rounded_rsqrt::<H, L>(rounded_sum::<H, L>(
            rounded_square::<H, L>(saved),
            -1.0,
        )))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        // `1/sqrt(x²-1)`. Same overflow split as `asinh`: `|x|` replaces
        // `sqrt(x²-1)` only after `x²-1` is infinite.
        let radicand = square_minus_one(saved);
        let direct = gy.div(radicand.sqrt());
        let scaled = gy.div(saved.abs());
        L::select(radicand.cmpeq(L::splat(f32::INFINITY)), scaled, direct)
    }
}
