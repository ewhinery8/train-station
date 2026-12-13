//! `asin`, `acos` and `atan` on F64 registers, and their derivatives: plain IEEE f64 add, sub,
//! mul, div, sqrt, compare, blend and bit operations in a fixed order (no FMA, no host libm), so
//! scalar, SSE2, AVX2 and AVX-512 return the same bits. A few ULP.
//!
//! The value cores are the FreeBSD `e_asin`, `e_acos` and `s_atan` algorithms (the minimax
//! rational `R(z)` for `asin` and `acos`, four argument reductions and an eleven-term polynomial
//! for `atan`), each branch evaluated per lane and selected by compare.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::min_ident_chars)]

use super::trig_f64::with_sign_of;
use crate::ops::shared::lanes::WideLanes;

const PIO2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PIO2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
const PI: f64 = 2.0 * PIO2_HI;
/// `R(z) = z P(z) / Q(z)` of the arcsine, `P` from `PS0` and `Q` from `1`.
const ASIN_P: [f64; 6] = [
    f64::from_bits(0x3fc5_5555_5555_5555),
    f64::from_bits(0xbfd4_d612_03eb_6f7d),
    f64::from_bits(0x3fc9_c155_0e88_4455),
    f64::from_bits(0xbfa4_8228_b568_8f3b),
    f64::from_bits(0x3f49_efe0_7501_b288),
    f64::from_bits(0x3f02_3de1_0dfd_f709),
];
const ASIN_Q: [f64; 5] = [
    1.0,
    f64::from_bits(0xc003_3a27_1c8a_2d4b),
    f64::from_bits(0x4000_2ae5_9c59_8ac8),
    f64::from_bits(0xbfe6_066c_1b8d_0159),
    f64::from_bits(0x3fb3_b8c5_b12e_9282),
];
/// Clears the low word of a double: the high part `f` of `sqrt(z)` with `f * f` exact.
const HIGH_WORD: f64 = f64::from_bits(0xffff_ffff_0000_0000);
/// `|x|` from here (`0x3fef3333` in the high word) `asin` uses the short form.
const ASIN_NEAR_ONE: f64 = f64::from_bits(0x3fef_3333_0000_0000);
/// `2^-26`: below it `asin(x)` is `x`.
const ASIN_TINY: f64 = f64::from_bits(0x3e50_0000_0000_0000);
/// `2^-27`: below it `atan(x)` is `x`.
const ATAN_TINY: f64 = f64::from_bits(0x3e40_0000_0000_0000);
const ATAN_HI: [f64; 4] = [
    f64::from_bits(0x3fdd_ac67_0561_bb4f),
    f64::from_bits(0x3fe9_21fb_5444_2d18),
    f64::from_bits(0x3fef_730b_d281_f69b),
    f64::from_bits(0x3ff9_21fb_5444_2d18),
];
const ATAN_LO: [f64; 4] = [
    f64::from_bits(0x3c7a_2b7f_222f_65e2),
    f64::from_bits(0x3c81_a626_3314_5c07),
    f64::from_bits(0x3c70_0788_7af0_cbbd),
    f64::from_bits(0x3c91_a626_3314_5c07),
];
/// The even-index and odd-index coefficients `AT[0], AT[2], ...` and `AT[1], AT[3], ...` of
/// `atan(t) = t - t (z S1(w) + w S2(w))`, `z = t^2`, `w = z^2`.
const ATAN_EVEN: [f64; 6] = [
    f64::from_bits(0x3fd5_5555_5555_550d),
    f64::from_bits(0x3fc2_4924_9200_83ff),
    f64::from_bits(0x3fb7_45cd_c54c_206e),
    f64::from_bits(0x3fb1_0d66_a0d0_3d51),
    f64::from_bits(0x3fa9_7b4b_2476_0deb),
    f64::from_bits(0x3f90_ad3a_e322_da11),
];
const ATAN_ODD: [f64; 5] = [
    f64::from_bits(0xbfc9_9999_9998_ebc4),
    f64::from_bits(0xbfbc_71c6_fe23_1671),
    f64::from_bits(0xbfb3_b0f2_af74_9a6d),
    f64::from_bits(0xbfad_de2d_52de_fd9a),
    f64::from_bits(0xbfa2_b444_2c6a_6c2f),
];

/// `z P(z) / Q(z)`, the rational part of the arcsine and arccosine.
// Provenance: FreeBSD 14.3.0 lib/msun/src/e_asin.c and e_acos.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn rational<W: WideLanes>(z: W) -> W {
    let mut numerator = W::splat(ASIN_P[5]);
    for index in (0..5).rev() {
        numerator = numerator.mul(z).add(W::splat(ASIN_P[index]));
    }

    let mut denominator = W::splat(ASIN_Q[4]);
    for index in (0..4).rev() {
        denominator = denominator.mul(z).add(W::splat(ASIN_Q[index]));
    }

    z.mul(numerator).div(denominator)
}

/// `result`, except that a NaN lane of `x` stays `x` (sign and payload).
#[inline(always)]
fn keep_nan<W: WideLanes>(x: W, result: W) -> W {
    W::select(x.cmpeq(x), result, x)
}

/// `1 - x^2` as `(1 - x)(1 + x)`: no cancellation near `|x| = 1`.
#[inline(always)]
pub(crate) fn one_minus_square_f64<W: WideLanes>(x: W) -> W {
    W::splat(1.0).sub(x).mul(W::splat(1.0).add(x))
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/e_asin.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn asin_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let small = x.add(x.mul(rational(x.mul(x))));

    let z = W::splat(1.0).sub(magnitude).mul(W::splat(0.5));
    let root = z.sqrt();
    let ratio = rational(z);
    let near = W::splat(PIO2_HI).sub(
        W::splat(2.0)
            .mul(root.add(root.mul(ratio)))
            .sub(W::splat(PIO2_LO)),
    );
    let high = root.and_bits(W::splat(HIGH_WORD));
    let residual = z.sub(high.mul(high)).div(root.add(high));
    let half_pi = W::splat(0.5 * PIO2_HI);
    let far = half_pi.sub(
        W::splat(2.0)
            .mul(root)
            .mul(ratio)
            .sub(W::splat(PIO2_LO).sub(W::splat(2.0).mul(residual)))
            .sub(half_pi.sub(W::splat(2.0).mul(high))),
    );
    let outer = W::select(magnitude.cmpge(W::splat(ASIN_NEAR_ONE)), near, far);

    let value = W::select(
        magnitude.cmplt(W::splat(0.5)),
        small,
        with_sign_of(outer, x),
    );
    let value = W::select(magnitude.cmplt(W::splat(ASIN_TINY)), x, value);
    let value = W::select(magnitude.cmpgt(W::splat(1.0)), W::splat(f64::NAN), value);
    keep_nan(x, value)
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/e_acos.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn acos_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let small = W::splat(PIO2_HI).sub(x.sub(W::splat(PIO2_LO).sub(x.mul(rational(x.mul(x))))));

    let z_negative = W::splat(1.0).add(x).mul(W::splat(0.5));
    let root_negative = z_negative.sqrt();
    let w_negative = rational(z_negative)
        .mul(root_negative)
        .sub(W::splat(PIO2_LO));
    let negative = W::splat(2.0).mul(W::splat(PIO2_HI).sub(root_negative.add(w_negative)));

    let z_positive = W::splat(1.0).sub(x).mul(W::splat(0.5));
    let root_positive = z_positive.sqrt();
    let high = root_positive.and_bits(W::splat(HIGH_WORD));
    let residual = z_positive.sub(high.mul(high)).div(root_positive.add(high));
    let w_positive = rational(z_positive).mul(root_positive).add(residual);
    let positive = W::splat(2.0).mul(high.add(w_positive));

    let value = W::select(x.cmplt(W::splat(0.0)), negative, positive);
    let value = W::select(magnitude.cmplt(W::splat(0.5)), small, value);
    let value = W::select(x.cmpeq(W::splat(1.0)), W::splat(0.0), value);
    let value = W::select(x.cmpeq(W::splat(-1.0)), W::splat(PI), value);
    let value = W::select(magnitude.cmpgt(W::splat(1.0)), W::splat(f64::NAN), value);
    keep_nan(x, value)
}

/// `a0 + w (a1 + w (a2 + ...))` over the coefficients in order.
#[inline(always)]
fn polynomial<W: WideLanes, const COUNT: usize>(w: W, coefficients: &[f64; COUNT]) -> W {
    let mut accumulator = W::splat(coefficients[COUNT - 1]);
    for index in (0..COUNT - 1).rev() {
        accumulator = accumulator.mul(w).add(W::splat(coefficients[index]));
    }
    accumulator
}

// Provenance: FreeBSD 14.3.0 lib/msun/src/s_atan.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn atan_f64<W: WideLanes>(x: W) -> W {
    let magnitude = x.abs();
    let below_half = magnitude.cmplt(W::splat(0.6875));
    let below_one = magnitude.cmplt(W::splat(1.1875));
    let below_three_halves = magnitude.cmplt(W::splat(2.4375));
    let tiny_range = magnitude.cmplt(W::splat(0.4375));

    // `t = numerator / denominator` after the reduction of the range, and the range's `atan` base.
    let numerator = W::select(
        tiny_range,
        magnitude,
        W::select(
            below_half,
            W::splat(2.0).mul(magnitude).sub(W::splat(1.0)),
            W::select(
                below_one,
                magnitude.sub(W::splat(1.0)),
                W::select(
                    below_three_halves,
                    magnitude.sub(W::splat(1.5)),
                    W::splat(-1.0),
                ),
            ),
        ),
    );
    let denominator = W::select(
        tiny_range,
        W::splat(1.0),
        W::select(
            below_half,
            W::splat(2.0).add(magnitude),
            W::select(
                below_one,
                magnitude.add(W::splat(1.0)),
                W::select(
                    below_three_halves,
                    W::splat(1.0).add(W::splat(1.5).mul(magnitude)),
                    magnitude,
                ),
            ),
        ),
    );
    let base = |table: &[f64; 4]| {
        W::select(
            tiny_range,
            W::splat(0.0),
            W::select(
                below_half,
                W::splat(table[0]),
                W::select(
                    below_one,
                    W::splat(table[1]),
                    W::select(below_three_halves, W::splat(table[2]), W::splat(table[3])),
                ),
            ),
        )
    };
    let high = base(&ATAN_HI);
    let low = base(&ATAN_LO);

    let t = numerator.div(denominator);
    let z = t.mul(t);
    let w = z.mul(z);
    let even = z.mul(polynomial(w, &ATAN_EVEN));
    let odd = w.mul(polynomial(w, &ATAN_ODD));
    let reduced = high.sub(t.mul(even.add(odd)).sub(low).sub(t));

    let value = W::select(
        magnitude.cmplt(W::splat(ATAN_TINY)),
        x,
        with_sign_of(reduced, x),
    );
    keep_nan(x, value)
}

/// `gy / sqrt(1 - x^2)`.
#[inline(always)]
pub(crate) fn asin_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    gy.div(one_minus_square_f64(x).sqrt())
}

/// `-gy / sqrt(1 - x^2)`.
#[inline(always)]
pub(crate) fn acos_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    gy.neg().div(one_minus_square_f64(x).sqrt())
}

/// `gy / (1 + x^2)`; two divisions by `|x|` keep `gy / x^2` once `x^2` overflows.
#[inline(always)]
pub(crate) fn atan_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    let square = x.mul(x);
    let direct = gy.div(W::splat(1.0).add(square));
    let magnitude = x.abs();
    let scaled = gy.div(magnitude).div(magnitude);
    W::select(square.cmpeq(W::splat(f64::INFINITY)), scaled, direct)
}
