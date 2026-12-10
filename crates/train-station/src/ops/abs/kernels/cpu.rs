use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{LaneOps, sign_f64};
use crate::ops::shared::lanes::Lanes;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::abs) struct AbsBody;

impl UnaryBody for AbsBody {
    const F64: bool = true;
    const COMPLEX: u8 = crate::ops::shared::complex::ABS;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input.abs()
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, input: L) -> L {
        input.abs()
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::abs) struct AbsVjpBody;

impl BinaryBody for AbsVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 19;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, x: L) -> L {
        // g * sgn(x), zero at ±0 (IEEE compares treat ±0 as equal).
        let pos = x.cmpgt(L::splat(0.0));
        let neg = x.cmplt(L::splat(0.0));
        let signed = L::select(pos, L::splat(1.0), L::splat(0.0));
        let signed = L::select(neg, L::splat(-1.0), signed);

        gy.mul(signed)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, x: L) -> L {
        gy.mul(sign_f64(x))
    }
}
