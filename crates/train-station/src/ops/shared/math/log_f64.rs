//! `log`, `log2`, `log10` and `log1p` on F64 registers: plain IEEE f64 add, sub, mul, div,
//! compare, blend and integer bit operations in a fixed order (no FMA, no host libm), so scalar,
//! SSE2, AVX2 and AVX-512 return the same bits. A few ULP.
//!
//! `x = 2^k (1 + f)` with `1 + f` in `[sqrt(2)/2, sqrt(2)]`, split from the bit pattern (a
//! subnormal is first scaled by `2^54`); `log1p(f)` is `2 atanh(f / (2 + f))` by the series of
//! [`math_wide`](super::wide), and the result adds `k` times the base's logarithm of 2 split
//! into an exactly multiplied high part and a low part. `log1p(x)` is `log(1 + x)` scaled by
//! `x / ((1 + x) - 1)`, which cancels the rounding of `1 + x`.

#![allow(clippy::min_ident_chars)]

use super::wide::{ATANH_SERIES, LN2_HI, LN2_LO, LOG2_E, horner};
use crate::ops::shared::lanes::WideLanes;

/// `2^52` as a value; its bit pattern adds a small integer to the mantissa.
const TWO52: f64 = f64::from_bits(0x4330_0000_0000_0000);
/// Scale that lifts a subnormal into the normal range.
const TWO54: f64 = 18_014_398_509_481_984.0;
const MANTISSA_MASK: f64 = f64::from_bits(0x000f_ffff_ffff_ffff);
/// `log10(2)` split so `k * LOG10_2_HI` is exact for `|k| < 2^20`.
const LOG10_2_HI: f64 = f64::from_bits(0x3fd3_4413_0000_0000);
const LOG10_2_LO: f64 = f64::from_bits(0x3e74_27de_7fbc_c47c);
/// `log10(e)`.
const LOG10_E: f64 = f64::from_bits(0x3fdb_cb7b_1526_e50e);

/// `(f, k)` with a positive normal or subnormal `x = 2^k (1 + f)` and `f` in
/// `[sqrt(2)/2 - 1, sqrt(2) - 1]`. A lane that is not positive and finite gives an unspecified
/// pair for the caller to replace.
#[inline(always)]
fn split<W: WideLanes>(x: W) -> (W, W) {
    let tiny = x.cmplt(W::splat(f64::MIN_POSITIVE));
    let x = W::select(tiny, x.mul(W::splat(TWO54)), x);
    let shift = W::select(tiny, W::splat(-54.0), W::splat(0.0));

    let biased = x
        .shr52_bits()
        .add_bits(W::splat(TWO52))
        .sub(W::splat(TWO52));
    let mantissa = x.and_bits(W::splat(MANTISSA_MASK)).add_bits(W::splat(1.0));

    let high = mantissa.cmpgt(W::splat(core::f64::consts::SQRT_2));
    let mantissa = W::select(high, mantissa.mul(W::splat(0.5)), mantissa);
    let carry = W::select(high, W::splat(1.0), W::splat(0.0));
    let k = biased.sub(W::splat(1023.0)).add(shift).add(carry);

    (mantissa.sub(W::splat(1.0)), k)
}

/// `ln(1 + f)` for `f` in `[sqrt(2)/2 - 1, sqrt(2) - 1]`.
#[inline(always)]
fn log1p_reduced<W: WideLanes>(f: W) -> W {
    let ratio = f.div(W::splat(2.0).add(f));
    let square = ratio.mul(ratio);
    ratio.add(ratio).mul(horner(square, &ATANH_SERIES))
}

/// `finite` on a positive finite lane; `-inf` at zero, `+inf` at infinity, NaN below zero, and a
/// NaN input stays itself (sign and payload).
#[inline(always)]
fn with_specials<W: WideLanes>(x: W, finite: W) -> W {
    let y = W::select(
        x.cmpeq(W::splat(f64::INFINITY)),
        W::splat(f64::INFINITY),
        finite,
    );
    let y = W::select(x.cmpeq(W::splat(0.0)), W::splat(f64::NEG_INFINITY), y);
    let y = W::select(x.cmplt(W::splat(0.0)), W::splat(f64::NAN), y);
    W::select(x.cmpeq(x), y, x)
}

#[inline(always)]
pub(crate) fn log_f64<W: WideLanes>(x: W) -> W {
    let (f, k) = split(x);
    let tail = k.mul(W::splat(LN2_LO));
    with_specials(x, k.mul(W::splat(LN2_HI)).add(log1p_reduced(f).add(tail)))
}

#[inline(always)]
pub(crate) fn log2_f64<W: WideLanes>(x: W) -> W {
    let (f, k) = split(x);
    with_specials(x, k.add(log1p_reduced(f).mul(W::splat(LOG2_E))))
}

#[inline(always)]
pub(crate) fn log10_f64<W: WideLanes>(x: W) -> W {
    let (f, k) = split(x);
    let head = k
        .mul(W::splat(LOG10_2_HI))
        .add(log1p_reduced(f).mul(W::splat(LOG10_E)));
    with_specials(x, head.add(k.mul(W::splat(LOG10_2_LO))))
}

/// `log(1 + x)`: with `u = 1 + x`, `log(u) x / (u - 1)` (exactly `x` when `u` rounds to 1, so
/// `-0` and tiny inputs keep their value).
#[inline(always)]
pub(crate) fn log1p_f64<W: WideLanes>(x: W) -> W {
    let one = W::splat(1.0);
    let u = one.add(x);
    let scaled = log_f64(u).mul(x.div(u.sub(one)));
    let y = W::select(u.cmpeq(one), x, scaled);
    let y = W::select(x.cmpeq(W::splat(f64::INFINITY)), W::splat(f64::INFINITY), y);
    W::select(x.cmpeq(x), y, x)
}
