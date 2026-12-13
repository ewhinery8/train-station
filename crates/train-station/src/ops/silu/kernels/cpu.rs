use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideBinary, WideLanes};
use crate::ops::shared::math::act::silu_lanes;
use crate::ops::shared::math::act_f64::{silu_f64, silu_vjp_f64};
use crate::ops::shared::math::act_half::{silu_half_lanes, silu_vjp_half};
use crate::ops::shared::math::exp_f64::exp_f64;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::silu) struct SiluBody;

impl UnaryBody for SiluBody {
    const F64: bool = true;
    const COMPLEX: u8 = 58;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        silu_lanes(input)
    }

    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, input: L) -> L {
        silu_half_lanes(input)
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
        silu_f64(input)
    }
}

/// `seed * s * (1 + x * (1 - s))` with `s = sigmoid(x)`, one f64 rounding to f32.
///
/// The VJP saves the input, as `silu_backward(grad, self)`. Where `s` underflows
/// for a large negative `x`, the product keeps the sign of the exact slope.
/// Lane `exp` keeps the rounded product within one f32 ULP of the libm slope.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SiluSlope;

impl WideBinary for SiluSlope {
    #[inline(always)]
    fn apply<W: WideLanes>(self, seed: W, value: W) -> W {
        let one = W::splat(1.0);
        let decay = exp_f64(value.neg());
        let growth = exp_f64(value);

        let positive = one.div(one.add(decay));
        let negative = growth.div(one.add(growth));
        let sigmoid = W::select(value.cmpge(W::splat(0.0)), positive, negative);
        let factor = one.add(value.mul(one.sub(sigmoid)));

        seed.mul(sigmoid.mul(factor))
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::silu) struct SiluVjpBody;

impl BinaryBody for SiluVjpBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        seed.map_wide_pair(input, SiluSlope)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        silu_vjp_f64(seed, input)
    }

    /// ATen's `silu_backward`: one float expression of the input.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, seed: L, input: L) -> L {
        silu_vjp_half(seed, input)
    }
}
