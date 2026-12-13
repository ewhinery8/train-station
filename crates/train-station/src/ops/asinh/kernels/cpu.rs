use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::asinh) struct AsinhBody;

impl UnaryBody for AsinhBody {
    const F64: bool = true;
    const COMPLEX: u8 = 53;
    const VECTOR_UNROLL: usize = 4;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper::asinh_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper_f64::asinh_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::asinh) struct AsinhVjpBody;

impl BinaryBody for AsinhVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 44;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper_f64::asinh_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * (x.pow(2) + 1).rsqrt()`, each operation rounded to half.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::math::inverse_half::{rounded_rsqrt, rounded_square, rounded_sum};

        gy.mul(rounded_rsqrt::<H, L>(rounded_sum::<H, L>(
            rounded_square::<H, L>(saved),
            1.0,
        )))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        // `1/sqrt(1+x²)`. Divide by `|x|` once `x²` overflows; the missing
        // `1/x²` is far below 1 ULP there, and the seed stays in the quotient.
        let square = saved.mul(saved);
        let direct = gy.div(L::splat(1.0).add(square).sqrt());
        let scaled = gy.div(saved.abs());

        L::select(square.cmpeq(L::splat(f32::INFINITY)), scaled, direct)
    }
}
