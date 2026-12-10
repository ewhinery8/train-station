use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::erf) struct ErfBody;

impl UnaryBody for ErfBody {
    const F64: bool = true;
    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::erf::erf_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::erf_f64::erf_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::erf) struct ErfVjpBody;

impl BinaryBody for ErfVjpBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::erf::erf_seeded_lanes(gy, saved)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::erf_f64::erf_vjp_f64(gy, saved)
    }

    /// ATen's half composition `2/sqrt(pi) * exp(-x.pow(2)) * grad`, each operation rounded.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::act_half::erf_vjp_half::<H, L>(
            gy,
            saved,
            core::f64::consts::FRAC_2_SQRT_PI as f32,
        )
    }
}
