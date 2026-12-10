use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::lane_ops::{LaneOps, sign_f64};
use crate::ops::shared::lanes::Lanes;

/// ATen `sign_kernel`: `(0 < x) - (x < 0)`, so ±0 and NaN give `+0`.
#[inline(always)]
fn sign_lanes<L: Lanes>(x: L) -> L {
    let positive = L::select(x.cmpgt(L::splat(0.0)), L::splat(1.0), L::splat(0.0));
    L::select(x.cmplt(L::splat(0.0)), L::splat(-1.0), positive)
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::sign) struct SignBody;

impl UnaryBody for SignBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        sign_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, input: L) -> L {
        sign_f64(input)
    }
}
