use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::tanh) struct TanhBody;

impl UnaryBody for TanhBody {
    const F64: bool = true;
    const COMPLEX: u8 = 52;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper::tanh_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::hyper_f64::tanh_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::tanh) struct TanhVjpBody;

impl BinaryBody for TanhVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 43;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper_f64::tanh_vjp_f64(gy, saved)
    }

    /// ATen's `tanh_backward` on a reduced float: the output `y` is the half-rounded `tanh(x)`, and `grad * (1 - y * y)` is formed in F32 with one rounding on store.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        let output = crate::ops::shared::lane_ops::round_lanes::<H, L>(
            crate::ops::shared::math::hyper::tanh_lanes(saved),
        );
        gy.mul(L::splat(1.0).sub(output.mul(output)))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::hyper::tanh_seeded_lanes(gy, saved)
    }
}
