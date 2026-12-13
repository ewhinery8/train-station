//! Activation lane formulas. Sigmoid and SiLU retain packed f64 intermediates until the
//! F32 output rounding. GELU lives in `math_gelu` (packed f64 lanes).

#![allow(clippy::too_many_arguments)]

use super::wide::exp_neg;
use crate::ops::shared::lanes::{LaneMask, Lanes, WideLanes, WideUnary};

/// Strictly negative inputs become `+0`. Both zeros keep their sign. NaN stays NaN.
#[inline(always)]
pub(crate) fn relu_lanes<L: Lanes>(x: L) -> L {
    let negative = x.cmplt(L::splat(0.0));
    L::select(negative, L::splat(0.0), x)
}

/// Subgradient is 0 at 0 and on negatives, and the seed on NaN (`threshold_backward`:
/// `x <= 0 ? 0 : gy`, false for NaN). Selection writes `+0`, not `gy * 0`.
#[inline(always)]
pub(crate) fn relu_grad<L: Lanes>(seed: L, x: L) -> L {
    let at_most_zero = x.cmple(L::splat(0.0));
    L::select(at_most_zero, L::splat(0.0), seed)
}

/// `x > 0` keeps `x`; otherwise `slope * x`. At 0 the value is `0 * slope`. A NaN input gives
/// its own NaN, quieted, whatever the slope: the product of two NaNs may carry either one.
#[inline(always)]
pub(crate) fn leaky_relu_lanes<L: Lanes>(x: L, slope: f32) -> L {
    let at_most_zero = x.cmple(L::splat(0.0));
    L::select(at_most_zero, x.mul(L::splat(slope)), x.add(L::splat(0.0)))
}

/// Derivative is 1 for `x > 0` and `slope` otherwise, including 0 and NaN.
#[inline(always)]
pub(crate) fn leaky_relu_grad<L: Lanes>(seed: L, x: L, slope: f32) -> L {
    let positive = x.cmpgt(L::splat(0.0));
    L::select(positive, seed, seed.mul(L::splat(slope)))
}

/// Sign-stable sigmoid. Nonnegative uses `1/(1+exp(-x))`; negative uses `exp(x)/(1+exp(x))`.
///
/// `+Inf` is 1, `-Inf` is 0, NaN stays NaN. Both zeros are 0.5.
#[inline(always)]
pub(crate) fn sigmoid_lanes<L: Lanes>(x: L) -> L {
    L::select(x.cmpne(x), x, x.map_wide(SigmoidForward))
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SigmoidForward;

impl WideUnary for SigmoidForward {
    #[inline(always)]
    fn apply<W: WideLanes>(self, x: W) -> W {
        let decay = exp_neg(x.abs());
        let denominator = W::splat(1.0).add(decay);
        W::select(
            x.cmplt(W::splat(0.0)),
            decay.div(denominator),
            W::splat(1.0).div(denominator),
        )
    }
}

/// Sign-stable SiLU. Nonnegative is `x/(1+exp(-x))`. Negative is `x*exp(x)/(1+exp(x))`.
///
/// `+Inf` is `+Inf`. `-Inf` is NaN (`-Inf * 0`). NaN stays NaN.
#[inline(always)]
pub(crate) fn silu_lanes<L: Lanes>(x: L) -> L {
    L::select(x.cmpne(x), x, x.map_wide(SiluForward))
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SiluForward;

impl WideUnary for SiluForward {
    #[inline(always)]
    fn apply<W: WideLanes>(self, x: W) -> W {
        let decay = exp_neg(x.abs());
        let denominator = W::splat(1.0).add(decay);
        let value = W::select(
            x.cmplt(W::splat(0.0)),
            x.mul(decay).div(denominator),
            x.div(denominator),
        );

        // Here x/2 is an exact F32 value or midpoint. The positive correction x²/4
        // is too small for F64, but decides midpoint rounding toward +infinity.
        let tiny = x
            .mul(W::splat(0.5))
            .add(x.abs().mul(W::splat(f64::EPSILON)));
        let tiny = W::select(x.cmpeq(W::splat(0.0)), x, tiny);

        W::select(
            x.abs().cmplt(W::splat(2.0 * f64::from(f32::MIN_POSITIVE))),
            tiny,
            value,
        )
    }
}

/// ATen's scalar clamp, `min(max(x, min), max)`, for non-NaN bounds. NaN input stays NaN.
///
/// Values inside `[min, max]` pass through. Reversed bounds give `max` for every ordered input.
#[inline(always)]
pub(crate) fn clamp_lanes<L: Lanes>(x: L, min: f32, max: f32) -> L {
    let low = L::splat(min);
    let high = L::splat(max);
    let raised = L::select(x.cmplt(low), low, x);
    L::select(raised.cmpgt(high), high, raised)
}

/// ATen's one-sided `clamp_backward` (`clamp_min`: `x > bound`; `clamp_max`: `x < bound`): the
/// seed passes only strictly on the kept side, exact `+0` at the bound, for NaN input and NaN bound.
/// `ABOVE` is the `clamp_min` form; infinities on the kept side still pass (no open-bound trick).
#[inline(always)]
pub(crate) fn clamp_side_grad<const ABOVE: bool, L: Lanes>(seed: L, x: L, bound: f32) -> L {
    let bound = L::splat(bound);
    let kept = if ABOVE {
        x.cmpgt(bound)
    } else {
        x.cmplt(bound)
    };
    L::select(kept, seed, L::splat(0.0))
}

/// ATen's scalar-bound `clamp_backward`: the seed passes only strictly inside `(min, max)`.
///
/// The endpoints, NaN input, NaN bounds and reversed bounds all give exact `+0`.
#[inline(always)]
pub(crate) fn clamp_grad<L: Lanes>(seed: L, x: L, min: f32, max: f32) -> L {
    let inside = x.cmpgt(L::splat(min)).and(x.cmplt(L::splat(max)));
    L::select(inside, seed, L::splat(0.0))
}

#[cfg(test)]
mod tests;
