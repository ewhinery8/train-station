use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::atan) struct AtanBody;

impl UnaryBody for AtanBody {
    const F64: bool = true;
    const COMPLEX: u8 = 49;
    const VECTOR_UNROLL: usize = 4;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::atan::atan_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::inverse_f64::atan_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::atan) struct AtanVjpBody;

impl BinaryBody for AtanVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 40;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::inverse_f64::atan_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad / (x * x + 1)`, each operation rounded to half.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::math::inverse_half::{rounded_square, rounded_sum};

        gy.div(rounded_sum::<H, L>(rounded_square::<H, L>(saved), 1.0))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        // `1/(1+x²)`. Two divisions by `|x|` keep `seed/x²` when `x²` overflows.
        let square = saved.mul(saved);
        let direct = gy.div(L::splat(1.0).add(square));
        let magnitude = saved.abs();
        let scaled = gy.div(magnitude).div(magnitude);

        L::select(square.cmpeq(L::splat(f32::INFINITY)), scaled, direct)
    }
}
