//! `erf` and `erfc` on F64 registers, and the derivative `2/sqrt(pi) exp(-x^2)`: plain IEEE f64
//! operations in a fixed order (no FMA, no host libm), so scalar, SSE2, AVX2 and AVX-512 return
//! the same bits. A few ULP.
//!
//! The value cores are the FreeBSD `s_erf` algorithm (rational approximations on `[0, 0.84375)`,
//! `[0.84375, 1.25)`, `[1.25, 1/0.35)` and `[1/0.35, 28)`, the tails through
//! `exp(-z^2 - 0.5625) exp((z - x)(z + x) + R/S)` with `z` the high word of `x`), every range
//! evaluated per lane and selected by compare. The derivative forms `exp(-x^2)` the same way, so
//! `-x^2` is not rounded before the exponential.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::excessive_precision, clippy::min_ident_chars)]

use super::exp_f64::exp_f64;
use super::trig_f64::with_sign_of;
use super::wide::horner;
use crate::ops::shared::lanes::WideLanes;

const ERX: f64 = 8.45062911510467529297e-01;
const EFX8: f64 = 1.02703333676410069053e+00;
/// `R(z) = P(z) / Q(z)` of `erf(x) = x + x R(x^2)` on `|x| < 0.84375`.
const PP: [f64; 5] = [
    1.28379167095512558561e-01,
    -3.25042107247001499370e-01,
    -2.84817495755985104766e-02,
    -5.77027029648944159157e-03,
    -2.37630166566501626084e-05,
];
const QQ: [f64; 6] = [
    1.0,
    3.97917223959155352819e-01,
    6.50222499887672944485e-02,
    5.08130628187576562776e-03,
    1.32494738004321644526e-04,
    -3.96022827877536812320e-06,
];
/// `erf(1 + s) - ERX` on `0.84375 <= |x| < 1.25`.
const PA: [f64; 7] = [
    -2.36211856075265944077e-03,
    4.14856118683748331666e-01,
    -3.72207876035701323847e-01,
    3.18346619901161753674e-01,
    -1.10894694282396677476e-01,
    3.54783043256182359371e-02,
    -2.16637559486879084300e-03,
];
const QA: [f64; 7] = [
    1.0,
    1.06420880400844228286e-01,
    5.40397917702171048937e-01,
    7.18286544141962662868e-02,
    1.26171219808761642112e-01,
    1.36370839120290507362e-02,
    1.19844998467991074170e-02,
];
/// The tail exponent correction on `1.25 <= |x| < 1/0.35`.
const RA: [f64; 8] = [
    -9.86494403484714822705e-03,
    -6.93858572707181764372e-01,
    -1.05586262253232909814e+01,
    -6.23753324503260060396e+01,
    -1.62396669462573470355e+02,
    -1.84605092906711035994e+02,
    -8.12874355063065934246e+01,
    -9.81432934416914548592e+00,
];
const SA: [f64; 9] = [
    1.0,
    1.96512716674392571292e+01,
    1.37657754143519042600e+02,
    4.34565877475229228821e+02,
    6.45387271733267880336e+02,
    4.29008140027567833386e+02,
    1.08635005541779435134e+02,
    6.57024977031928170135e+00,
    -6.04244152148580987438e-02,
];
/// The tail exponent correction on `1/0.35 <= |x| < 28`.
const RB: [f64; 7] = [
    -9.86494292470009928597e-03,
    -7.99283237680523006574e-01,
    -1.77579549177547519889e+01,
    -1.60636384855821916062e+02,
    -6.37566443368389627722e+02,
    -1.02509513161107724954e+03,
    -4.83519191608651397019e+02,
];
const SB: [f64; 8] = [
    1.0,
    3.03380607434824582924e+01,
    3.25792512996573918826e+02,
    1.53672958608443695994e+03,
    3.19985821950859553908e+03,
    2.55305040643316442583e+03,
    4.74528541206955367215e+02,
    -2.24409524465858183362e+01,
];

/// Clears the low word of a double: the high part `z` of `x` with `z * z` exact.
const HIGH_WORD: f64 = f64::from_bits(0xffff_ffff_0000_0000);
/// `|x|` bounds of the ranges (the high words `0x3e300000`, `0x3c700000`, `0x3fd00000`,
/// `0x3feb0000`, `0x3ff40000`, `0x4006db6d` and `0x40180000` of the reference).
const TWO_POW_NEG_28: f64 = f64::from_bits(0x3e30_0000_0000_0000);
const TWO_POW_NEG_56: f64 = f64::from_bits(0x3c70_0000_0000_0000);
const ONE_QUARTER: f64 = 0.25;
const LOW_END: f64 = 0.84375;
const MIDDLE_END: f64 = 1.25;
const TAIL_SPLIT: f64 = f64::from_bits(0x4006_db6d_0000_0000);
const ERF_ONE_FROM: f64 = 6.0;
/// From here `erfc` is zero (positive) or two (negative).
const ERFC_END: f64 = 28.0;
/// From here `exp(-x^2 / 2)` is below the smallest subnormal.
const HALF_SQUARE_END: f64 = 40.0;

/// `result`, except that a NaN lane of `x` stays `x` (sign and payload).
#[inline(always)]
fn keep_nan<W: WideLanes>(x: W, result: W) -> W {
    W::select(x.cmpeq(x), result, x)
}

/// `R(x^2)` of the small range.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn small_ratio<W: WideLanes>(x: W) -> W {
    let z = x.mul(x);
    horner(z, &PP).div(horner(z, &QQ))
}

/// `erfc(m)` for `0.84375 <= m < 1.25`.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erfc_middle<W: WideLanes>(magnitude: W) -> W {
    let s = magnitude.sub(W::splat(1.0));
    W::splat(1.0)
        .sub(W::splat(ERX))
        .sub(horner(s, &PA).div(horner(s, &QA)))
}

/// `erfc(m)` for `1.25 <= m < 28`: `exp(first - 0.5625) exp(second + R/S) / m`, where `first` and
/// `second` split `-m^2` (`-z^2` and `(z - m)(z + m)` for any split `z` of `m`).
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erfc_tail_from<W: WideLanes>(magnitude: W, (first, second): (W, W)) -> W {
    let s = W::splat(1.0).div(magnitude.mul(magnitude));
    let near = magnitude.cmplt(W::splat(TAIL_SPLIT));
    let r = W::select(near, horner(s, &RA), horner(s, &RB));
    let big_s = W::select(near, horner(s, &SA), horner(s, &SB));
    let first = exp_f64(first.sub(W::splat(0.5625)));
    let second = exp_f64(second.add(r.div(big_s)));

    first.mul(second).div(magnitude)
}

/// `erfc(m)` for `1.25 <= m < 28`.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erfc_tail<W: WideLanes>(magnitude: W) -> W {
    let z = magnitude.and_bits(W::splat(HIGH_WORD));
    erfc_tail_from(
        magnitude,
        (z.neg().mul(z), z.sub(magnitude).mul(z.add(magnitude))),
    )
}

/// `erfc(|x| / sqrt2)` for `1.25 <= |x| / sqrt2 < 28`, with `exp(-x^2 / 2)` formed from the
/// exact high-word square of `x`, so the rounded `|x| / sqrt2` does not scale the exponent (a
/// relative error of `x^2 eps / 2` in the tail). Used by the normal CDF.
#[inline(always)]
pub(crate) fn erfc_tail_half_square<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let z = magnitude.and_bits(W::splat(HIGH_WORD));
    let half = W::splat(0.5);
    erfc_tail_from(
        magnitude.mul(W::splat(core::f64::consts::FRAC_1_SQRT_2)),
        (
            z.neg().mul(z).mul(half),
            z.sub(magnitude).mul(z.add(magnitude)).mul(half),
        ),
    )
}

/// `erfc(m)` for `0.84375 <= m < 28`, with `tail` the value of the tail range for `m`.
#[inline(always)]
fn erfc_positive<W: WideLanes>(magnitude: W, tail: W) -> W {
    W::select(
        magnitude.cmplt(W::splat(MIDDLE_END)),
        erfc_middle(magnitude),
        tail,
    )
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn erf_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let tiny = W::splat(0.125).mul(W::splat(8.0).mul(x).add(W::splat(EFX8).mul(x)));

    let small = W::select(
        magnitude.cmplt(W::splat(TWO_POW_NEG_28)),
        tiny,
        x.add(x.mul(small_ratio(x))),
    );

    let outer = W::select(
        magnitude.cmplt(W::splat(ERF_ONE_FROM)),
        W::splat(1.0).sub(erfc_positive(magnitude, erfc_tail(magnitude))),
        W::splat(1.0),
    );

    keep_nan(
        x,
        W::select(
            magnitude.cmplt(W::splat(LOW_END)),
            small,
            with_sign_of(outer, x),
        ),
    )
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn erfc_f64<W: WideLanes>(x: W) -> W {
    erfc_with_tail(x, erfc_tail(x.abs()))
}

/// [`erfc_f64`] with the tail range's value for `|x|` given (any value where `|x|` is below
/// `1.25`; the range is selected by compare).
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_erf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn erfc_with_tail<W: WideLanes>(x: W, tail: W) -> W {
    let magnitude = x.abs();
    let negative = x.cmplt(W::splat(0.0));
    let y = small_ratio(x);
    let upper = W::splat(0.5).sub(x.sub(W::splat(0.5)).add(x.mul(y)));
    let lower = W::splat(1.0).sub(x.add(x.mul(y)));
    let below_quarter = W::select(magnitude.cmplt(W::splat(ONE_QUARTER)), lower, upper);

    let small = W::select(
        magnitude.cmplt(W::splat(TWO_POW_NEG_56)),
        W::splat(1.0).sub(x),
        W::select(negative, lower, below_quarter),
    );

    let positive = erfc_positive(magnitude, tail);
    let middle = W::select(negative, W::splat(2.0).sub(positive), positive);
    let beyond = W::select(negative, W::splat(2.0), W::splat(0.0));
    let outer = W::select(magnitude.cmplt(W::splat(ERFC_END)), middle, beyond);

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(LOW_END)), small, outer),
    )
}

/// `exp(-x^2)`, with `x^2` as the exact product of the high word and a correction so it is not
/// rounded before the exponential; zero from `|x| >= 28`, where it is below the smallest
/// subnormal, and NaN for NaN.
#[inline(always)]
pub(crate) fn exp_neg_square_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let z = magnitude.and_bits(W::splat(HIGH_WORD));
    let value = exp_f64(z.mul(z).neg()).mul(exp_f64(z.sub(magnitude).mul(z.add(magnitude))));

    keep_nan(
        x,
        W::select(magnitude.cmplt(W::splat(ERFC_END)), value, W::splat(0.0)),
    )
}

/// `exp(-x^2 / 2)` from the exact high-word square of `x` (as [`exp_neg_square_f64`]); zero from
/// `|x| >= 40`, below the smallest subnormal, and NaN for NaN.
#[inline(always)]
pub(crate) fn exp_neg_half_square_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let z = magnitude.and_bits(W::splat(HIGH_WORD));
    let half = W::splat(0.5);
    let value = exp_f64(z.mul(z).mul(half).neg())
        .mul(exp_f64(z.sub(magnitude).mul(z.add(magnitude)).mul(half)));

    keep_nan(
        x,
        W::select(
            magnitude.cmplt(W::splat(HALF_SQUARE_END)),
            value,
            W::splat(0.0),
        ),
    )
}

/// `seed * (2/sqrt(pi)) exp(-x^2)`, the gradient of `erf`.
#[inline(always)]
pub(crate) fn erf_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    let slope = W::splat(core::f64::consts::FRAC_2_SQRT_PI).mul(exp_neg_square_f64(x));
    seed.mul(slope)
}

/// `seed * (-2/sqrt(pi)) exp(-x^2)`, the gradient of `erfc`.
#[inline(always)]
pub(crate) fn erfc_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    let slope = W::splat(-core::f64::consts::FRAC_2_SQRT_PI).mul(exp_neg_square_f64(x));
    seed.mul(slope)
}
