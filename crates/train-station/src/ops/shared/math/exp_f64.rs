//! `exp`, `exp2` and `expm1` on F64 registers: plain IEEE f64 add, sub, mul, div, compare and
//! blend in a fixed order (no FMA, no host libm), so scalar, SSE2, AVX2 and AVX-512 return the
//! same bits. About 1 ULP.
//!
//! Range reduction is Cody-Waite by `ln 2` with the degree-13 Taylor polynomial of
//! [`math_wide`](super::wide) on `|r| <= ln2 / 2`. `2^n` is built from the exponent field
//! (exact for `|n| <= 1022`), applied as two factors `2^n1 * 2^n2` so the last multiply is the only
//! rounding of a subnormal result and the largest finite results do not overflow early.

#![allow(clippy::min_ident_chars)]

use super::wide::{EXP_TAYLOR, LN2_HI, LN2_LO, LOG2_E, ROUND_MAGIC, horner};
use crate::ops::shared::lanes::WideLanes;

/// Largest `x` whose `exp` is finite: `ln(f64::MAX)`.
const EXP_OVERFLOW: f64 = 709.782_712_893_384;
/// Below this `exp` rounds to zero (`exp(x) < 2^-1075`).
const EXP_UNDERFLOW: f64 = -745.133_219_101_941_2;
/// Below this `expm1` is `-1` exactly (`exp(x) < 2^-54`).
const EXPM1_FLOOR: f64 = -38.0;
/// From this exponent `-1` is below half a unit of the result and `expm1` is `exp`.
const EXPM1_BIG: f64 = 60.0;
/// Taylor coefficients of `(exp(r) - 1) / r`, `1/1!` onward.
const EXPM1_TAYLOR: [f64; 13] = {
    let mut shifted = [0.0; 13];
    let mut index = 0;
    while index < 13 {
        shifted[index] = EXP_TAYLOR[index + 1];
        index += 1;
    }
    shifted
};

/// `value` rounded to the nearest integer, ties to even, for `|value| < 2^50`.
#[inline(always)]
fn round_wide<W: WideLanes>(value: W) -> W {
    value.add(W::splat(ROUND_MAGIC)).sub(W::splat(ROUND_MAGIC))
}

/// `2^n` for an integral `|n| <= 1022`, from the exponent field.
#[inline(always)]
fn pow2<W: WideLanes>(n: W) -> W {
    W::splat(1.0).add_bits(n.add(W::splat(ROUND_MAGIC)).shl52_bits())
}

/// `x` limited to `[-limit, limit]`; a NaN stays a NaN.
#[inline(always)]
fn clamped<W: WideLanes>(x: W, limit: f64) -> W {
    let high = W::splat(limit);
    let low = W::splat(-limit);
    W::select(x.cmpgt(high), high, W::select(x.cmplt(low), low, x))
}

/// `value * 2^n` as `2^(n/2)` then `2^(n - n/2)`.
#[inline(always)]
fn scale_two_step<W: WideLanes>(value: W, n: W) -> W {
    let first = round_wide(n.mul(W::splat(0.5)));
    value.mul(pow2(first)).mul(pow2(n.sub(first)))
}

/// `result`, except that a NaN lane of `x` stays `x` (sign and payload).
#[inline(always)]
fn keep_nan<W: WideLanes>(x: W, result: W) -> W {
    W::select(x.cmpeq(x), result, x)
}

/// `(r, n)` with `x = n ln2 + r`.
#[inline(always)]
fn reduce<W: WideLanes>(x: W) -> (W, W) {
    let n = round_wide(x.mul(W::splat(LOG2_E)));
    let r = x.sub(n.mul(W::splat(LN2_HI))).sub(n.mul(W::splat(LN2_LO)));
    (r, n)
}

#[inline(always)]
pub(crate) fn exp_f64<W: WideLanes>(x: W) -> W {
    let (r, n) = reduce(clamped(x, 1100.0));
    let y = scale_two_step(horner(r, &EXP_TAYLOR), n);

    let y = W::select(x.cmpgt(W::splat(EXP_OVERFLOW)), W::splat(f64::INFINITY), y);
    let y = W::select(x.cmplt(W::splat(EXP_UNDERFLOW)), W::splat(0.0), y);

    keep_nan(x, y)
}

#[inline(always)]
pub(crate) fn exp2_f64<W: WideLanes>(x: W) -> W {
    let clamped_x = clamped(x, 1200.0);
    let n = round_wide(clamped_x);
    let r = clamped_x.sub(n).mul(W::splat(core::f64::consts::LN_2));
    let y = scale_two_step(horner(r, &EXP_TAYLOR), n);

    let y = W::select(x.cmpge(W::splat(1024.0)), W::splat(f64::INFINITY), y);
    let y = W::select(x.cmplt(W::splat(-1075.0)), W::splat(0.0), y);

    keep_nan(x, y)
}

/// `exp(x) - 1`: `2^n p + (2^n - 1)` with `p = exp(r) - 1` from its own series, so the result
/// keeps its relative accuracy near zero (`-0` stays `-0`) and near `-1`.
#[inline(always)]
pub(crate) fn expm1_f64<W: WideLanes>(x: W) -> W {
    let (r, n) = reduce(clamped(x, 1100.0));
    let p = r.mul(horner(r, &EXPM1_TAYLOR));
    let scale = pow2(n);
    let middle = p.mul(scale).add(scale.sub(W::splat(1.0)));
    let big = scale_two_step(p.add(W::splat(1.0)), n);

    let y = W::select(n.cmpge(W::splat(EXPM1_BIG)), big, middle);
    let y = W::select(n.cmpeq(W::splat(0.0)), p, y);
    let y = W::select(x.cmpgt(W::splat(EXP_OVERFLOW)), W::splat(f64::INFINITY), y);
    let y = W::select(x.cmplt(W::splat(EXPM1_FLOOR)), W::splat(-1.0), y);

    keep_nan(x, y)
}
