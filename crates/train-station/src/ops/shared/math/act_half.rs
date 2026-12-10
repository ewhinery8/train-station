//! The retained half-format forward and autograd rounding of `erf`, `erfc`, `sigmoid` and `silu`.
//! ATen differentiates `erf` and `erfc` as ordinary half tensor operations
//! (`2/sqrt(pi) * exp(-x.pow(2)) * grad`), so every intermediate is rounded to the half format
//! before the next operation reads it; `sigmoid_backward` reads the rounded output once and
//! `silu_backward` is one float expression of the input.

use super::exp::exp_lanes;
use crate::dtype::Half;
use crate::ops::shared::lane_ops::round_lanes;
use crate::ops::shared::lanes::Lanes;

/// Preserve the established half forward's F32 exponential and quotient rounding.
#[inline(always)]
pub(crate) fn sigmoid_half_lanes<L: Lanes>(x: L) -> L {
    let one = L::splat(1.0);
    let negative = x.cmplt(L::splat(0.0));
    let positive = one.div(one.add(exp_lanes(x.neg())));
    let exp_x = exp_lanes(x);
    let negative_branch = exp_x.div(one.add(exp_x));

    L::select(negative, negative_branch, positive)
}

/// Preserve the established half forward's F32 exponential, product and quotient rounding.
#[inline(always)]
pub(crate) fn silu_half_lanes<L: Lanes>(x: L) -> L {
    let one = L::splat(1.0);
    let negative = x.cmplt(L::splat(0.0));
    let positive = x.div(one.add(exp_lanes(x.neg())));
    let exp_x = exp_lanes(x);
    let negative_branch = x.mul(exp_x).div(one.add(exp_x));

    L::select(negative, negative_branch, positive)
}

/// `scale * exp(-x^2) * seed` with `x^2`, the exponential, the scaled slope and the product each
/// rounded to the half format (`scale` is `2/sqrt(pi)` for `erf` and its negation for `erfc`).
#[inline(always)]
pub(crate) fn erf_vjp_half<H: Half, L: Lanes>(seed: L, x: L, scale: f32) -> L {
    let square = round_lanes::<H, L>(x.mul(x));
    let exponential = round_lanes::<H, L>(exp_lanes(square.neg()));
    let slope = round_lanes::<H, L>(exponential.mul(L::splat(scale)));
    round_lanes::<H, L>(slope.mul(seed))
}

/// `seed * (1 - y) * y`, `y` the half-rounded `sigmoid(x)`: BF16 evaluates it in float with one
/// rounding on store; F16 is ATen's `a * (Half(1) - b) * b` in the half type, so `1 - y`, the
/// product with the seed and the final product each round.
#[inline(always)]
pub(crate) fn sigmoid_vjp_half<H: Half, L: Lanes>(seed: L, x: L) -> L {
    let y = round_lanes::<H, L>(sigmoid_half_lanes(x));

    if H::ROUNDS_EACH_OPERATION {
        let complement = round_lanes::<H, L>(L::splat(1.0).sub(y));
        let scaled = round_lanes::<H, L>(seed.mul(complement));
        scaled.mul(y)
    } else {
        seed.mul(L::splat(1.0).sub(y)).mul(y)
    }
}

/// `seed * s * (1 + x * (1 - s))` in float with `s = 1 / (1 + exp(-x))` (the sigmoid): one rounding on store.
#[inline(always)]
pub(crate) fn silu_vjp_half<L: Lanes>(seed: L, x: L) -> L {
    let one = L::splat(1.0);
    let sigmoid = one.div(one.add(exp_lanes(x.neg())));
    seed.mul(sigmoid).mul(one.add(x.mul(one.sub(sigmoid))))
}
