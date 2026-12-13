//! `sigmoid`, `silu` and `relu` on F64 registers, and their derivatives: plain IEEE f64
//! operations in a fixed order (no FMA, no host libm), so scalar, SSE2, AVX2 and AVX-512 return
//! the same bits.
//!
//! Every sigmoid form comes from `e = exp(-|x|)`: `sigmoid(|x|) = 1 / (1 + e)` and
//! `sigmoid(-|x|) = e / (1 + e)`, each a single quotient with no cancellation, so the derivative
//! `sigmoid(x) sigmoid(-x)` and the SiLU slope `s (1 + x (1 - s))` (with `1 - s` the other
//! quotient) keep their relative accuracy where the saved output rounds to one or zero.

#![allow(clippy::min_ident_chars)]

use super::exp_f64::exp_f64;
use crate::ops::shared::lanes::WideLanes;

/// `(e, 1 + e)` with `e = exp(-|x|)`.
#[inline(always)]
fn exp_parts<W: WideLanes>(x: W) -> (W, W) {
    let e = exp_f64(x.abs().neg());
    (e, W::splat(1.0).add(e))
}

#[inline(always)]
pub(crate) fn sigmoid_f64<W: WideLanes>(x: W) -> W {
    let (e, denominator) = exp_parts(x);
    W::select(
        x.cmplt(W::splat(0.0)),
        e.div(denominator),
        W::splat(1.0).div(denominator),
    )
}

/// `x sigmoid(x)`: `x / (1 + e)` for a nonnegative lane, `x e / (1 + e)` below zero (`-Inf` is
/// `-Inf * 0`, NaN).
#[inline(always)]
pub(crate) fn silu_f64<W: WideLanes>(x: W) -> W {
    let (e, denominator) = exp_parts(x);
    // Keep the exponential normal until after the product in the negative tail.
    let half_exp = exp_f64(x.abs().neg().mul(W::splat(0.5)));
    let tail = x.mul(half_exp).mul(half_exp);
    let negative = W::select(e.cmplt(W::splat(f64::MIN_POSITIVE)), tail, x.mul(e));

    W::select(
        x.cmplt(W::splat(0.0)),
        negative.div(denominator),
        x.div(denominator),
    )
}

/// `seed * sigmoid'(x)`, with `sigmoid'(x) = e / (1 + e)^2`.
#[inline(always)]
pub(crate) fn sigmoid_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    let (e, denominator) = exp_parts(x);
    seed.mul(e.div(denominator.mul(denominator)))
}

/// `seed * s (1 + x (1 - s))` with `s = sigmoid(x)`; where `s` underflows for a large negative
/// `x` the product keeps the sign of the exact (negative) slope.
#[inline(always)]
pub(crate) fn silu_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    let (e, denominator) = exp_parts(x);
    let negative = x.cmplt(W::splat(0.0));
    let near_one = W::splat(1.0).div(denominator);
    let near_zero = e.div(denominator);
    let s = W::select(negative, near_zero, near_one);
    let complement = W::select(negative, near_one, near_zero);
    let ordinary = s.mul(W::splat(1.0).add(x.mul(complement)));

    let half_exp = exp_f64(x.abs().neg().mul(W::splat(0.5)));
    let tail = W::splat(1.0).add(x).mul(half_exp).mul(half_exp);
    let slope = W::select(x.cmplt(W::splat(-708.396_418_532_264_1)), tail, ordinary);

    seed.mul(slope)
}

/// Strictly negative lanes become `+0`; both zeros keep their sign and NaN stays NaN.
#[inline(always)]
pub(crate) fn relu_f64<W: WideLanes>(x: W) -> W {
    W::select(x.cmplt(W::splat(0.0)), W::splat(0.0), x)
}

/// `threshold_backward`: `x <= 0 ? 0 : seed`, the seed on NaN.
#[inline(always)]
pub(crate) fn relu_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    W::select(x.cmple(W::splat(0.0)), W::splat(0.0), seed)
}

/// `x > 0` keeps `x`; otherwise `slope * x` (the F64 scalar attribute as given). A NaN input
/// gives its own NaN, quieted, whatever the slope: the product of two NaNs may carry either one.
#[inline(always)]
pub(crate) fn leaky_relu_f64<W: WideLanes>(x: W, slope: f64) -> W {
    W::select(
        x.cmple(W::splat(0.0)),
        x.mul(W::splat(slope)),
        x.add(W::splat(0.0)),
    )
}

/// `seed` for `x > 0`, `slope * seed` otherwise (zero and NaN included).
#[inline(always)]
pub(crate) fn leaky_relu_vjp_f64<W: WideLanes>(seed: W, x: W, slope: f64) -> W {
    W::select(x.cmpgt(W::splat(0.0)), seed, seed.mul(W::splat(slope)))
}

/// `clamp` on F64 registers: the lane below `min` becomes `min`, then one above `max` becomes
/// `max`; NaN input passes through and reversed bounds give `max` (the f64 bounds as given).
#[inline(always)]
pub(crate) fn clamp_f64<W: WideLanes>(x: W, min: f64, max: f64) -> W {
    let low = W::splat(min);
    let high = W::splat(max);
    let raised = W::select(x.cmplt(low), low, x);
    W::select(raised.cmpgt(high), high, raised)
}

/// ATen's one-sided `clamp_backward` on F64 (`ABOVE`: `clamp_min`, `x > bound`; else `clamp_max`,
/// `x < bound`), the f64 bound as given; exact `+0` elsewhere.
#[inline(always)]
pub(crate) fn clamp_side_grad_f64<const ABOVE: bool, W: WideLanes>(seed: W, x: W, bound: f64) -> W {
    let bound = W::splat(bound);
    let kept = if ABOVE {
        x.cmpgt(bound)
    } else {
        x.cmplt(bound)
    };
    W::select(kept, seed, W::splat(0.0))
}

/// ATen's scalar-bound `clamp_backward`: the seed passes only strictly inside `(min, max)`, exact
/// `+0` elsewhere (endpoints, NaN input, reversed, equal or NaN bounds).
#[inline(always)]
pub(crate) fn clamp_grad_f64<W: WideLanes>(seed: W, x: W, (min, max): (f64, f64)) -> W {
    let zero = W::splat(0.0);
    let below_max = W::select(x.cmplt(W::splat(max)), seed, zero);
    W::select(x.cmpgt(W::splat(min)), below_max, zero)
}
