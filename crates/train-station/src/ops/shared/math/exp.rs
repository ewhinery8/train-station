//! Lane-generic `exp` / `exp2` / `expm1` cores. No libm. ≤ 1 ULP F32.
//!
//! Range reduction is Cody–Waite. `exp`/`exp2` use Taylor series; `exp2_hi_lo` uses
//! the musl/fdlibm Padé core with FMA.
//! `expm1` keeps the openlibm reduction and finish. The primary quotient is a
//! degree-6 FMA Horner. Scalar and SIMD share the same `Lanes` body.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::approx_constant)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::min_ident_chars)]

#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
use super::poly::exponent_delta_bits;
use super::poly::{scale_pow2, scale_pow2_fast};
use crate::ops::shared::lanes::{LaneMask, Lanes};

/// `ln(2)` split so `LN2_HI + LN2_LO` recovers the exact constant under FMA reduction.
const LN2_HI: f32 = 0.693_145_751_953_125;
const LN2_LO: f32 = 1.428_606_765_330_187_e-6;
/// Full `ln(2)` as an f32 pair (`hi + lo` matches the f64 constant).
const LN2_FULL_HI: f32 = f32::from_bits(0x3f31_7218);
const LN2_FULL_LO: f32 = f32::from_bits(0xb102_e308);
/// openlibm `expm1f` ln2 split and invln2 (hex floats).
const EXPM1_LN2_HI: f32 = 0.693_138_122_56; // 0x3f317180
const EXPM1_LN2_LO: f32 = 9.058_000_614_5e-6; // 0x3717f7d1
const EXPM1_INV_LN2: f32 = 1.442_695_021_6; // 0x3fb8aa3b
const INV_LN2: f32 = 1.442_695_040_888_963_4;
const EXP_OVERFLOW: f32 = 88.722_839;
const EXP_UNDERFLOW: f32 = -103.972_084;
const EXPM1_OVERFLOW: f32 = 88.722_839_355_468_75; // 0x42b17218 — openlibm hx gate
const EXPM1_LARGE_NEG: f32 = 18.714_973_449_7; // 0x4195b844 = 27·ln2
const EXPM1_TINY: f32 = 2.980_232_2e-8; // 2^-25

/// Padé coeffs for `(exp(r)-1)/r` on `|r| ≤ ln2/2` (musl/fdlibm `expf`).
const EXP_P1: f32 = 0.166_666_254_401_206_97;
const EXP_P2: f32 = -2.766_733_290_6e-3;

/// Degree-6 minimax of the openlibm quotient `(r1−t)/(6−r·t)` on `|r| ≤ ln2/2`.
const EXPM1_QUOTIENT: [u32; 7] = [
    0xbeaa_aaab,
    0xbdaa_aaab,
    0xbc88_888c,
    0xbb36_0a8d,
    0xb9d0_0504,
    0xb851_5e5c,
    0xb6c3_3dda,
];

/// Taylor coefficients of `(exp(r) − 1 − r) / r²`, `1/2!` … `1/7!`, as f32.
const EXP_Q: [u32; 6] = [
    0x3f00_0000,
    0x3e2a_aaab,
    0x3d2a_aaab,
    0x3c08_8889,
    0x3ab6_0b61,
    0x3950_0d01,
];

/// `exp(r)` on the reduced interval. Horner in `r`, no division.
#[inline(always)]
fn exp_series<L: Lanes>(r: L) -> L {
    let c = |bits: u32| L::splat(f32::from_bits(bits));
    let mut acc = c(EXP_Q[5]);
    acc = acc.fma(r, c(EXP_Q[4]));
    acc = acc.fma(r, c(EXP_Q[3]));
    acc = acc.fma(r, c(EXP_Q[2]));
    acc = acc.fma(r, c(EXP_Q[1]));
    acc = acc.fma(r, c(EXP_Q[0]));

    let inner = r.fma(acc, L::splat(1.0));
    r.fma(inner, L::splat(1.0))
}

/// `r·c / (2 − c)` with `c = r − r²·P(r²)`.
// Provenance: musl 1.1.12 src/math/expf.c, FreeBSD/Sun coefficients and reduction; see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn exp_pade_fraction<L: Lanes>(r: L) -> L {
    let t = r.mul(r);
    let p = L::splat(EXP_P2).fma(t, L::splat(EXP_P1));
    let c = r.sub(t.mul(p));
    r.mul(c).div(L::splat(2.0).sub(c))
}

// Provenance: musl 1.1.12 src/math/expf.c, FreeBSD/Sun coefficients and reduction; see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn exp_kernel<L: Lanes>(r: L) -> L {
    L::splat(1.0).add(r).add(exp_pade_fraction(r))
}

// Provenance: musl 1.1.12 src/math/expf.c, FreeBSD/Sun coefficients and reduction; see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn reduce_ln2<L: Lanes>(x: L) -> (L, L) {
    let n = x.mul(L::splat(INV_LN2)).round();
    let r = L::splat(-LN2_HI).fma(n, x);
    let r = L::splat(-LN2_LO).fma(n, r);
    (r, n)
}

/// openlibm argument reduction: `(r, n, c)` with residual `c = (hi−r)−lo`.
/// Mul/add only (coeffs assume non-FMA association).
// Provenance: OpenLibm 0.8.7 src/s_expm1f.c, adapted quotient/reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn reduce_ln2_expm1<L: Lanes>(x: L) -> (L, L, L) {
    let ax = x.abs();
    let half = L::splat(f32::from_bits(0x3eb1_7218));
    let one_five = L::splat(f32::from_bits(0x3f85_1592));
    let small = ax.cmple(half);
    let mid = ax.cmpgt(half).and(ax.cmplt(one_five));
    let n_mid = L::select(x.cmplt(L::splat(0.0)), L::splat(-1.0), L::splat(1.0));

    // trunc(invln2·x ± ½): openlibm round-half-away, not IEEE ties-to-even.
    let biased = x
        .mul(L::splat(EXPM1_INV_LN2))
        .add(L::select(
            x.cmplt(L::splat(0.0)),
            L::splat(-0.5),
            L::splat(0.5),
        ))
        .trunc();
    let n = L::select(small, L::splat(0.0), L::select(mid, n_mid, biased));

    let hi = x.sub(n.mul(L::splat(EXPM1_LN2_HI)));
    let lo = n.mul(L::splat(EXPM1_LN2_LO));
    let r = hi.sub(lo);
    let c = hi.sub(r).sub(lo);

    let r = L::select(small, x, r);
    let c = L::select(small, L::splat(0.0), c);

    (r, n, c)
}

/// Quotient `P(r)` in the primary `e = ½r²·P(r)` term.
// Provenance: OpenLibm 0.8.7 src/s_expm1f.c, adapted quotient/reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn expm1_quotient<L: Lanes>(r: L) -> L {
    let c = |bits: u32| L::splat(f32::from_bits(bits));
    let mut acc = c(EXPM1_QUOTIENT[6]);
    acc = acc.fma(r, c(EXPM1_QUOTIENT[5]));
    acc = acc.fma(r, c(EXPM1_QUOTIENT[4]));
    acc = acc.fma(r, c(EXPM1_QUOTIENT[3]));
    acc = acc.fma(r, c(EXPM1_QUOTIENT[2]));
    acc = acc.fma(r, c(EXPM1_QUOTIENT[1]));
    acc.fma(r, c(EXPM1_QUOTIENT[0]))
}

/// Primary `e` term. The openlibm quotient is a degree-6 FMA Horner.
// Provenance: OpenLibm 0.8.7 src/s_expm1f.c, adapted quotient/reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn expm1_primary_e<L: Lanes>(r: L) -> (L, L) {
    let hxs = r.mul(L::splat(0.5).mul(r));
    (hxs.mul(expm1_quotient(r)), hxs)
}

#[inline(always)]
pub(crate) fn exp_finite<L: Lanes>(x: L) -> L {
    let (r, n) = reduce_ln2(x);
    scale_pow2_fast(exp_series(r), n)
}

/// `exp(x)` for lanes at or below zero, with the bits of [`exp_finite`].
///
/// Such lanes have `n <= 0`, so the only range test is the lower one. When every lane has
/// `n >= -125` the series, which lies in `[0.5, 2)`, stays normal under `2^n`: the scaling is
/// exact and is one add on the exponent field, the same value the two factors of
/// [`scale_pow2_fast`] produce.
#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn exp_nonpositive<L: Lanes>(x: L) -> L {
    let (r, n) = reduce_ln2(x);
    let series = exp_series(r);

    if n.cmplt(L::splat(-125.0)).any() {
        return scale_pow2(series, n);
    }

    series.add_i32_bits(exponent_delta_bits(n))
}

/// [`exp_lanes`] for lanes that are at or below zero and not NaN, with the same bits.
///
/// Such lanes need neither the overflow nor the NaN selection. A lane below the underflow
/// bound is `+0.0`: it is raised as `exp(0)` and cleared, so a masked (`-inf`) lane does
/// not send its vector to the out-of-range exponent path.
#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn exp_lanes_nonpositive<L: Lanes>(x: L) -> L {
    let below = x.cmplt(L::splat(EXP_UNDERFLOW));
    let powers = exp_nonpositive(L::select(below, L::splat(0.0), x));

    L::select(below, L::splat(0.0), powers)
}

#[inline(always)]
pub(crate) fn exp_lanes<L: Lanes>(x: L) -> L {
    let overflow = x.cmpgt(L::splat(EXP_OVERFLOW));
    let underflow = x.cmplt(L::splat(EXP_UNDERFLOW));
    let nan = x.cmpne(x);

    let y = exp_finite(x);
    let y = L::select(overflow, L::splat(f32::INFINITY), y);
    let y = L::select(underflow, L::splat(0.0), y);

    L::select(nan, x, y)
}

#[inline(always)]
pub(crate) fn exp2_lanes<L: Lanes>(x: L) -> L {
    let overflow = x.cmpgt(L::splat(128.0));
    let underflow = x.cmplt(L::splat(-150.0));
    let nan = x.cmpne(x);

    let n = x.round();
    let r = x.sub(n);
    let r_ln2 = L::splat(LN2_HI).fma(r, L::splat(LN2_LO).mul(r));
    let y = scale_pow2_fast(exp_series(r_ln2), n);

    let y = L::select(overflow, L::splat(f32::INFINITY), y);
    let y = L::select(underflow, L::splat(0.0), y);

    L::select(nan, x, y)
}

/// `exp2(t_hi + t_lo)`. The low word is folded into the reduced argument.
// Provenance: musl 1.1.12 src/math/expf.c Padé core, adapted to base 2 (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn exp2_hi_lo<L: Lanes>(t_hi: L, t_lo: L) -> L {
    let overflow = t_hi.cmpgt(L::splat(128.0));
    let underflow = t_hi.cmplt(L::splat(-150.0));
    let nan = t_hi.cmpne(t_hi);

    let n0 = t_hi.round();
    let mut frac_hi = t_hi.sub(n0);
    let frac_lo = t_lo;
    let sum = frac_hi.add(frac_lo);
    let up = sum.cmpgt(L::splat(0.5));
    let down = sum.cmplt(L::splat(-0.5));
    frac_hi = L::select(up, frac_hi.sub(L::splat(1.0)), frac_hi);
    frac_hi = L::select(down, frac_hi.add(L::splat(1.0)), frac_hi);

    let n = L::select(
        down,
        n0.sub(L::splat(1.0)),
        L::select(up, n0.add(L::splat(1.0)), n0),
    );

    let (reduced, reduced_lo) = super::poly::mul_pair(
        (frac_hi, frac_lo),
        (L::splat(LN2_FULL_HI), L::splat(LN2_FULL_LO)),
    );
    let kernel = exp_kernel(reduced);
    let y = scale_pow2(kernel.fma(reduced_lo, kernel), n);

    let y = L::select(overflow, L::splat(f32::INFINITY), y);
    let y = L::select(underflow, L::splat(0.0), y);

    L::select(nan, t_hi, y)
}

// Provenance: OpenLibm 0.8.7 src/s_expm1f.c, adapted quotient/reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn expm1_k1<L: Lanes>(r: L, e_k: L) -> L {
    let low = L::splat(-2.0).mul(e_k.sub(r.add(L::splat(0.5))));
    let high = L::splat(1.0).add(L::splat(2.0).mul(r.sub(e_k)));
    L::select(r.cmplt(L::splat(-0.25)), low, high)
}

// Provenance: OpenLibm 0.8.7 src/s_expm1f.c, adapted quotient/reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn expm1_scaled<L: Lanes>(r: L, n: L, e_k: L) -> L {
    let far = scale_pow2_fast(L::splat(1.0).add(r).sub(e_k), n).sub(L::splat(1.0));
    let two_neg_n = scale_pow2_fast(L::splat(1.0), n.neg());
    let mid_lo = scale_pow2_fast(L::splat(1.0).sub(two_neg_n).sub(e_k.sub(r)), n);
    let mid_hi = scale_pow2_fast(r.sub(e_k.add(two_neg_n)).add(L::splat(1.0)), n);

    let low = n.cmpge(L::splat(2.0)).and(n.cmplt(L::splat(23.0)));
    let high = n.cmpge(L::splat(23.0)).and(n.cmple(L::splat(56.0)));

    let y = L::select(low, mid_lo, far);
    L::select(high, mid_hi, y)
}

/// One reconstruction when every lane shares `k`. Mixed lanes keep the same formulas.
// Provenance: OpenLibm 0.8.7 src/s_expm1f.c, adapted quotient/reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn expm1_lanes<L: Lanes>(x: L) -> L {
    let (r, n, c) = reduce_ln2_expm1(x);
    let (e, hxs) = expm1_primary_e(r);
    let e_k = r.mul(e.sub(c)).sub(c).sub(hxs);
    let in_span = n.cmpgt(L::splat(-2.0)).and(n.cmple(L::splat(56.0)));

    let y = if !n.cmpne(L::splat(1.0)).any() {
        expm1_k1(r, e_k)
    } else if !n.cmpne(L::splat(0.0)).any() {
        r.sub(r.mul(e).sub(hxs))
    } else if !n.cmpne(L::splat(-1.0)).any() {
        L::splat(0.5).mul(r.sub(e_k)).sub(L::splat(0.5))
    } else if !n.cmplt(L::splat(2.0)).any() && !n.cmpge(L::splat(23.0)).any() {
        let two_neg_n = scale_pow2_fast(L::splat(1.0), n.neg());
        scale_pow2_fast(L::splat(1.0).sub(two_neg_n).sub(e_k.sub(r)), n)
    } else if !n.cmplt(L::splat(23.0)).any() && !n.cmpgt(L::splat(56.0)).any() {
        let two_neg_n = scale_pow2_fast(L::splat(1.0), n.neg());
        scale_pow2_fast(r.sub(e_k.add(two_neg_n)).add(L::splat(1.0)), n)
    } else if !in_span.any() {
        scale_pow2_fast(L::splat(1.0).add(r).sub(e_k), n).sub(L::splat(1.0))
    } else {
        let y0 = r.sub(r.mul(e).sub(hxs));
        let y_m1 = L::splat(0.5).mul(r.sub(e_k)).sub(L::splat(0.5));
        let y = expm1_scaled(r, n, e_k);
        let y = L::select(n.cmpeq(L::splat(0.0)), y0, y);
        let y = L::select(n.cmpeq(L::splat(1.0)), expm1_k1(r, e_k), y);
        L::select(n.cmpeq(L::splat(-1.0)), y_m1, y)
    };

    let y = L::select(x.abs().cmplt(L::splat(EXPM1_TINY)), x, y);
    let y = L::select(
        x.cmpge(L::splat(EXPM1_OVERFLOW)),
        L::splat(f32::INFINITY),
        y,
    );
    let y = L::select(x.cmplt(L::splat(-EXPM1_LARGE_NEG)), L::splat(-1.0), y);
    let y = L::select(x.cmpeq(L::splat(f32::INFINITY)), L::splat(f32::INFINITY), y);
    let y = L::select(x.cmpeq(L::splat(f32::NEG_INFINITY)), L::splat(-1.0), y);

    L::select(x.cmpne(x), x, y)
}
