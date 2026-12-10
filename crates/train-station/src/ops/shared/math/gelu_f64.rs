//! Erf GELU on F64 registers: `x Phi(x)` and `seed (Phi(x) + x phi(x))` with `Phi(x) =
//! erfc(-x / sqrt2) / 2` from the FreeBSD `erfc` cores of `math_erf_f64`, plain IEEE f64
//! operations in a fixed order (no FMA, no host libm), so scalar, SSE2, AVX2 and AVX-512 return
//! the same bits.
//!
//! `Phi` is never `(1 + erf) / 2`: the lower tail keeps its relative accuracy to the underflow
//! edge (the tail exponent `exp(-x^2 / 2)` is formed from the exact square of `x`, so `x /
//! sqrt2` does not scale it), and the derivative `Phi + x phi` has no cancellation except at
//! its zero near `x = -0.7518`. The Tanh form is [`super::gelu::gelu_tanh_f64`].

use super::erf_f64::{erfc_tail_half_square, erfc_with_tail, exp_neg_half_square_f64};
use super::gelu::NORMAL_DENSITY_ZERO;
use crate::ops::shared::lanes::WideLanes;

/// The standard normal CDF.
#[inline(always)]
fn normal_cdf<W: WideLanes>(x: W) -> W {
    let argument = x.neg().mul(W::splat(core::f64::consts::FRAC_1_SQRT_2));
    W::splat(0.5).mul(erfc_with_tail(argument, erfc_tail_half_square(x)))
}

/// Erf GELU `x Phi(x)`. NaN stays NaN and `-Inf` is NaN (`-Inf * 0`).
#[inline(always)]
pub(crate) fn gelu_erf_f64<W: WideLanes>(x: W) -> W {
    x.mul(normal_cdf(x))
}

/// `seed * (Phi(x) + x phi(x))`.
#[inline(always)]
pub(crate) fn gelu_erf_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    let density = W::splat(NORMAL_DENSITY_ZERO).mul(exp_neg_half_square_f64(x));
    seed.mul(normal_cdf(x).add(x.mul(density)))
}
