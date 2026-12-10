//! `sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh` on F64 registers, and their derivatives:
//! plain IEEE f64 operations in a fixed order (no FMA, no host libm), so scalar, SSE2, AVX2 and
//! AVX-512 return the same bits. A few ULP.
//!
//! The forms are the FreeBSD ones, over the F64 `expm1`, `exp`, `log` and `log1p` of
//! [`math_exp_f64`](super::exp_f64) and [`math_log_f64`](super::log_f64): `sinh` and
//! `tanh` from `expm1`, `cosh` and large `sinh` from `exp` (two half-exponent factors past the
//! `exp` overflow), and the inverse functions from one logarithm per lane whose argument and
//! correction are selected by range.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::min_ident_chars)]

use super::exp_f64::{exp_f64, expm1_f64};
use super::inverse_f64::one_minus_square_f64;
use super::log_f64::{log_f64, log1p_f64};
use super::trig_f64::with_sign_of;
use crate::ops::shared::lanes::WideLanes;

/// `|x|` below `2^-26` `sinh(x)` and `asinh(x)` are `x`; below `2^-32` so is `atanh(x)`.
const TWO_POW_NEG_26: f64 = f64::from_bits(0x3e50_0000_0000_0000);
const ATANH_TINY: f64 = f64::from_bits(0x3df0_0000_0000_0000);
/// `|x|` from here `sinh` is `exp(|x|) / 2`.
const SINH_EXP_FROM: f64 = 22.0;
/// `|x|` from here `exp` is evaluated as the square of `exp(|x| / 2)`, which stays finite until
/// `sinh` and `cosh` overflow (about 710.4758).
const SPLIT_EXP_FROM: f64 = 700.0;
/// `ln(2) / 2`: below it `cosh` is `1 + t^2 / (2 (1 + t))` with `t = expm1(|x|)`.
const COSH_SMALL: f64 = 0.346_573_590_279_972_65;
/// `|x|` above this `tanh` is one (`1 - 2 / (expm1(2 |x|) + 2)` rounds to it from 20).
const TANH_ONE_FROM: f64 = 20.0;
/// `ln(3) / 2` and `ln(5/3) / 2`: the ranges of the `tanh` forms.
const TANH_HIGH: f64 = 0.549_306_144_334_054_8;
const TANH_MIDDLE: f64 = 0.255_412_811_882_995_3;
const TWO_POW_26: f64 = 67_108_864.0;

/// `result`, except that a NaN lane of `x` stays `x` (sign and payload).
#[inline(always)]
fn keep_nan<W: WideLanes>(x: W, result: W) -> W {
    W::select(x.cmpeq(x), result, x)
}

/// `exp(magnitude) / 2` for `magnitude >= 0`, finite up to the overflow of `sinh` and `cosh`.
// Provenance: FreeBSD 14.3.0 lib/msun/src/e_sinh.c and e_cosh.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn half_exp<W: WideLanes>(magnitude: W) -> W {
    let direct = W::splat(0.5).mul(exp_f64(magnitude));
    let half = exp_f64(magnitude.mul(W::splat(0.5)));
    let split = W::splat(0.5).mul(half).mul(half);
    W::select(magnitude.cmplt(W::splat(SPLIT_EXP_FROM)), direct, split)
}

// Keep unoptimized unrolled drivers from duplicating this large frame per vector.
// Provenance: FreeBSD 14.3.0 lib/msun/src/e_sinh.c (Sun); see THIRD-PARTY-NOTICES.md.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn sinh_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let t = expm1_f64(W::select(
        magnitude.cmpgt(W::splat(SINH_EXP_FROM)),
        W::splat(SINH_EXP_FROM),
        magnitude,
    ));
    let one_plus = t.add(W::splat(1.0));
    let below_one = W::splat(2.0).mul(t).sub(t.mul(t).div(one_plus));
    let above_one = t.add(t.div(one_plus));
    let moderate = W::splat(0.5).mul(W::select(
        magnitude.cmplt(W::splat(1.0)),
        below_one,
        above_one,
    ));

    let value = W::select(
        magnitude.cmplt(W::splat(SINH_EXP_FROM)),
        moderate,
        half_exp(magnitude),
    );
    let value = with_sign_of(value, x);

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(TWO_POW_NEG_26)), x, value),
    )
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/e_cosh.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn cosh_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let t = expm1_f64(W::select(
        magnitude.cmpgt(W::splat(COSH_SMALL)),
        W::splat(COSH_SMALL),
        magnitude,
    ));
    let small = W::splat(1.0).add(t.mul(t).div(W::splat(2.0).mul(W::splat(1.0).add(t))));

    let e = exp_f64(W::select(
        magnitude.cmplt(W::splat(SPLIT_EXP_FROM)),
        magnitude,
        W::splat(0.0),
    ));
    let moderate = W::splat(0.5).mul(e.add(W::splat(1.0).div(e)));
    let outer = W::select(
        magnitude.cmplt(W::splat(SPLIT_EXP_FROM)),
        moderate,
        half_exp(magnitude),
    );

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(COSH_SMALL)), small, outer),
    )
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/s_tanh.c, adapted ranges (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn tanh_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let is_high = magnitude.cmpgt(W::splat(TANH_MIDDLE));
    let argument = W::select(
        is_high,
        W::splat(2.0).mul(magnitude),
        W::splat(-2.0).mul(magnitude),
    );
    let t = expm1_f64(W::select(
        magnitude.cmpgt(W::splat(TANH_ONE_FROM)),
        W::splat(0.0),
        argument,
    ));
    let denominator = t.add(W::splat(2.0));
    let high = W::splat(1.0).sub(W::splat(2.0).div(denominator));
    let middle = t.div(denominator);
    let low = t.neg().div(denominator);

    let value = W::select(
        magnitude.cmpgt(W::splat(TANH_HIGH)),
        high,
        W::select(is_high, middle, low),
    );
    let value = W::select(
        magnitude.cmpgt(W::splat(TANH_ONE_FROM)),
        W::splat(1.0),
        value,
    );
    let value = with_sign_of(value, x);

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(f64::MIN_POSITIVE)), x, value),
    )
}

/// `log(u)`, or on a `is_low` lane `log1p(z)` for `u = 1 + z`: `log(u)` scaled by `z / (u - 1)`
/// so the rounding of `1 + z` cancels, and `z` itself once `u` rounds to one.
#[inline(always)]
fn selected_log<W: WideLanes>(u: W, z: W, is_low: W::Mask) -> W {
    let logarithm = log_f64(u);
    let scaled = W::select(
        u.cmpeq(W::splat(1.0)),
        z,
        logarithm.mul(z.div(u.sub(W::splat(1.0)))),
    );
    W::select(is_low, scaled, logarithm)
}

/// `ln 2` on a lane at or above `2^26`, where `asinh` and `acosh` are `log(|x|) + ln 2`.
#[inline(always)]
fn large_tail<W: WideLanes>(is_big: W::Mask) -> W {
    W::select(is_big, W::splat(core::f64::consts::LN_2), W::splat(0.0))
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/s_asinh.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn asinh_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let square = magnitude.mul(magnitude);
    let root = square.add(W::splat(1.0)).sqrt();
    let is_low = magnitude.cmplt(W::splat(2.0));
    let is_big = magnitude.cmpge(W::splat(TWO_POW_26));

    let low_z = magnitude.add(square.div(root.add(W::splat(1.0))));
    let middle = W::splat(2.0)
        .mul(magnitude)
        .add(W::splat(1.0).div(root.add(magnitude)));
    let z = W::select(is_low, low_z, W::splat(0.0));
    let u = W::select(
        is_low,
        W::splat(1.0).add(low_z),
        W::select(is_big, magnitude, middle),
    );

    let logarithm = selected_log(u, z, is_low).add(large_tail::<W>(is_big));
    let value = with_sign_of(logarithm, x);

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(TWO_POW_NEG_26)), x, value),
    )
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/e_acosh.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn acosh_f64<W: WideLanes>(x: W) -> W {
    let is_low = x.cmplt(W::splat(2.0));
    let is_big = x.cmpge(W::splat(TWO_POW_26));
    let below = x.sub(W::splat(1.0));

    let low_z = below.add(below.mul(below).add(W::splat(2.0).mul(below)).sqrt());
    let middle = W::splat(2.0)
        .mul(x)
        .sub(W::splat(1.0).div(x.add(x.sub(W::splat(1.0)).mul(x.add(W::splat(1.0))).sqrt())));
    let z = W::select(is_low, low_z, W::splat(0.0));
    let u = W::select(
        is_low,
        W::splat(1.0).add(low_z),
        W::select(is_big, x, middle),
    );

    let value = selected_log(u, z, is_low).add(large_tail::<W>(is_big));
    let value = W::select(x.cmplt(W::splat(1.0)), W::splat(f64::NAN), value);
    keep_nan(x, value)
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/e_atanh.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn atanh_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let double = W::splat(2.0).mul(magnitude);
    let is_small = magnitude.cmplt(W::splat(0.5));
    let quotient =
        W::select(is_small, double.mul(magnitude), double).div(W::splat(1.0).sub(magnitude));
    let z = W::select(is_small, double.add(quotient), quotient);

    let value = with_sign_of(W::splat(0.5).mul(log1p_f64(z)), x);
    let value = W::select(magnitude.cmpgt(W::splat(1.0)), W::splat(f64::NAN), value);

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(ATANH_TINY)), x, value),
    )
}

/// `gy * cosh(x)`.
#[inline(always)]
pub(crate) fn sinh_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    gy.mul(cosh_f64(x))
}

/// `gy * sinh(x)`.
#[inline(always)]
pub(crate) fn cosh_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    gy.mul(sinh_f64(x))
}

/// `gy * sech^2(x)` as `4 d / (1 + d)^2` with `d = exp(-2 |x|)`: no cancellation where `tanh(x)`
/// is near one (ATen's `1 - tanh(x)^2` of the rounded output loses up to a hundred ULP there).
#[inline(always)]
pub(crate) fn tanh_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    let decay = exp_f64(W::splat(-2.0).mul(x.abs()));
    let denominator = W::splat(1.0).add(decay);
    gy.mul(W::splat(4.0).mul(decay).div(denominator.mul(denominator)))
}

/// `gy / sqrt(1 + x^2)`; the quotient by `|x|` replaces it once `x^2` overflows (the missing
/// `1 / x^2` is far below an ULP there).
#[inline(always)]
pub(crate) fn asinh_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    let square = x.mul(x);
    let direct = gy.div(W::splat(1.0).add(square).sqrt());
    let scaled = gy.div(x.abs());
    W::select(square.cmpeq(W::splat(f64::INFINITY)), scaled, direct)
}

/// `gy / sqrt(x^2 - 1)`, with the same overflow split as [`asinh_vjp_f64`].
#[inline(always)]
pub(crate) fn acosh_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    // `|x|` keeps the sign of the zero radicand at `x = -1` positive, as `x * x - 1`.
    let magnitude = x.abs();
    let radicand = magnitude
        .sub(W::splat(1.0))
        .mul(magnitude.add(W::splat(1.0)));
    let direct = gy.div(radicand.sqrt());
    let scaled = gy.div(magnitude);
    W::select(radicand.cmpeq(W::splat(f64::INFINITY)), scaled, direct)
}

/// `gy / (1 - x^2)`.
#[inline(always)]
pub(crate) fn atanh_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    gy.div(one_minus_square_f64(x))
}
