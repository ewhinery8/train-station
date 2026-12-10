//! Shared packed-f64 helpers: Horner evaluation, `exp(-m)` and `log1p` on the unit interval.
//!
//! Every function is plain IEEE f64 add, sub, mul, div, compare and blend in a fixed
//! order, with no FMA and no host libm, so scalar, SSE2, AVX2 and AVX-512 return the same bits.

use crate::ops::shared::lanes::WideLanes;

/// `exp(-m)` is exactly zero past this magnitude (`exp(-700)` is near `1e-304`).
///
/// Any finite f32 seed times the true value still rounds to an f32 zero, and a
/// saturated slope stays an exact zero so an infinite seed gives NaN as before.
pub(crate) const EXP_LIMIT: f64 = 700.0;
pub(crate) const LOG2_E: f64 = std::f64::consts::LOG2_E;
/// `1.5 * 2^52`: adding it rounds to an integer and leaves that integer in the low bits.
pub(crate) const ROUND_MAGIC: f64 = f64::from_bits(0x4338_0000_0000_0000);
/// `ln 2` split so `n * LN2_HI` is exact for `|n| < 2^20`.
pub(crate) const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
pub(crate) const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// `1/k!` for `k = 0..=13`: Taylor coefficients of `exp(r)`, used for `|r| <= ln2 / 2`.
pub(crate) const EXP_TAYLOR: [f64; 14] = [
    f64::from_bits(0x3ff0000000000000), // 1.0
    f64::from_bits(0x3ff0000000000000), // 1.0
    f64::from_bits(0x3fe0000000000000), // 0.5
    f64::from_bits(0x3fc5555555555555), // 0.16666666666666666
    f64::from_bits(0x3fa5555555555555), // 0.041666666666666664
    f64::from_bits(0x3f81111111111111), // 0.008333333333333333
    f64::from_bits(0x3f56c16c16c16c17), // 0.001388888888888889
    f64::from_bits(0x3f2a01a01a01a01a), // 0.0001984126984126984
    f64::from_bits(0x3efa01a01a01a01a), // 2.48015873015873e-05
    f64::from_bits(0x3ec71de3a556c734), // 2.7557319223985893e-06
    f64::from_bits(0x3e927e4fb7789f5c), // 2.755731922398589e-07
    f64::from_bits(0x3e5ae64567f544e4), // 2.505210838544172e-08
    f64::from_bits(0x3e21eed8eff8d898), // 2.08767569878681e-09
    f64::from_bits(0x3de6124613a86d09), // 1.6059043836821613e-10
];
/// `sum c[k] x^k` by Horner's rule in the written order.
#[inline(always)]
pub(crate) fn horner<W: WideLanes, const COUNT: usize>(x: W, coefficients: &[f64; COUNT]) -> W {
    let mut accumulator = W::splat(coefficients[COUNT - 1]);
    let mut index = COUNT - 1;
    while index > 0 {
        index -= 1;
        accumulator = accumulator.mul(x).add(W::splat(coefficients[index]));
    }
    accumulator
}

/// `exp(-magnitude)` for `magnitude >= 0`: Cody-Waite reduction by `ln 2`, a
/// degree-13 Taylor polynomial on `|r| <= ln2 / 2`, and an exact `2^n` scale
/// added to the exponent field. Exactly zero past [`EXP_LIMIT`]. Branch-free.
///
/// Relative error is below `2.3e-16` (measured against a 60-digit reference).
#[inline(always)]
pub(crate) fn exp_neg<W: WideLanes>(magnitude: W) -> W {
    let limit = W::splat(EXP_LIMIT);
    let beyond = magnitude.cmpgt(limit);

    let exponent = W::select(beyond, limit, magnitude).neg();
    let shifted = exponent.mul(W::splat(LOG2_E)).add(W::splat(ROUND_MAGIC));
    let n = shifted.sub(W::splat(ROUND_MAGIC));
    let reduced = exponent
        .sub(n.mul(W::splat(LN2_HI)))
        .sub(n.mul(W::splat(LN2_LO)));

    let scaled = horner(reduced, &EXP_TAYLOR).add_bits(shifted.shl52_bits());

    W::select(beyond, W::splat(0.0), scaled)
}

/// `sum 1/(2k+1) w^k` for `k = 0..12`, the series of `atanh(u) / u` in `w = u^2`.
pub(crate) const ATANH_SERIES: [f64; 12] = [
    1.0,
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
];

/// `ln(1 + x)` for `x` in `[0, 1]`: `2 atanh(w)` with `w = x / (2 + x)` in `[0, 1/3]`.
///
/// `w` is formed from `x` itself, so a tiny `x` keeps full relative accuracy. The series is
/// cut after `w^22` (`w^2 <= 1/9`): the truncated tail is below `1.6e-13` of the sum
/// (arithmetic), and `logaddexp` measures `1e-11` at its worst lane (160-digit reference).
/// Exactly `0` at `x = 0`.
#[inline(always)]
pub(crate) fn log1p_unit<W: WideLanes>(x: W) -> W {
    let ratio = x.div(W::splat(2.0).add(x));
    let square = ratio.mul(ratio);
    ratio.add(ratio).mul(horner(square, &ATANH_SERIES))
}
