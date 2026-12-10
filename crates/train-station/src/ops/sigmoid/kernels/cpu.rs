use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideBinary, WideLanes};
use crate::ops::shared::math::act::sigmoid_lanes;
use crate::ops::shared::math::act_f64::{sigmoid_f64, sigmoid_vjp_f64};
use crate::ops::shared::math::act_half::{sigmoid_half_lanes, sigmoid_vjp_half};
use crate::ops::shared::math::exp_f64::exp_f64;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::sigmoid) struct SigmoidBody;

impl UnaryBody for SigmoidBody {
    const F64: bool = true;
    const COMPLEX: u8 = 57;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        sigmoid_lanes(input)
    }

    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, input: L) -> L {
        sigmoid_half_lanes(input)
    }

    #[inline(always)]
    fn apply_half_pair<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> (L, L) {
        (
            self.apply_half::<H, L>(left),
            self.apply_half::<H, L>(right),
        )
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        sigmoid_f64(input)
    }
}

/// `seed * exp(-|x|) / (1 + exp(-|x|))^2`, one f64 rounding to f32.
///
/// The VJP saves the input. An f32 quotient, including `y * (1 - y)` of the
/// rounded output, is more than 2 ULP from this slope. Lane `exp` keeps the
/// rounded product within one f32 ULP of the libm slope.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SigmoidSlope;

impl WideBinary for SigmoidSlope {
    #[inline(always)]
    fn apply<W: WideLanes>(self, seed: W, value: W) -> W {
        let exponent = exp_f64(value.abs().neg());
        let denominator = W::splat(1.0).add(exponent);
        seed.mul(exponent).div(denominator.mul(denominator))
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::sigmoid) struct SigmoidVjpBody;

impl BinaryBody for SigmoidVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 56;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        seed.map_wide_pair(input, SigmoidSlope)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        sigmoid_vjp_f64(seed, input)
    }

    /// ATen's `sigmoid_backward` on the half-rounded output.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, seed: L, input: L) -> L {
        sigmoid_vjp_half::<H, L>(seed, input)
    }
}
