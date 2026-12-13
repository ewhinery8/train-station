//! `asin` / `acos` on `Lanes`. f32 polynomials and `sqrt`, no libm.
//!
//! OpenLibm's Sun rational approximation is shared by `asin` and `acos`.
//! The complementary `asin` range uses fdlibm's split square-root reconstruction
//! to keep cancellation in F32 registers.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::min_ident_chars)]

use super::trig::flip_sign;
use crate::ops::shared::lanes::Lanes;

const PS0: f32 = f32::from_bits(0x3e2a_aa75);
const PS1: f32 = f32::from_bits(0xbd2f_13ba);
const PS2: f32 = f32::from_bits(0xbc0d_d36b);
const QS1: f32 = f32::from_bits(0xbf34_e5ae);
const PIO2_HI: f32 = f32::from_bits(0x3fc9_0fda);
const PIO2_LO: f32 = f32::from_bits(0x33a2_2168);
const PI: f32 = f32::from_bits(0x4049_0fda);
const PIO4_HI: f32 = f32::from_bits(0x3f49_0fda);

/// `1 - x²` rounded once. A rounded `x²` loses the low bits that survive the
/// subtraction near `|x| = 1` (609 ULP of `asin'` at `0.99982774`).
#[inline(always)]
pub(crate) fn one_minus_square<L: Lanes>(x: L) -> L {
    x.neg().fma(x, L::splat(1.0))
}

/// `x² - 1` rounded once; the `acosh'` counterpart of [`one_minus_square`].
#[inline(always)]
pub(crate) fn square_minus_one<L: Lanes>(x: L) -> L {
    x.fma(x, L::splat(-1.0))
}

// Provenance: OpenLibm 0.8.7 src/e_asinf.c and e_asin.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn asin_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let abs_x = x.abs();
    let tiny = abs_x.cmplt(L::splat(f32::from_bits(0x3980_0000)));
    let small = abs_x.cmplt(L::splat(0.5));

    let low = asin_small(x);
    let high = flip_sign(asin_complement(abs_x), x);
    let y = L::select(small, low, high);
    let y = L::select(tiny, x, y);

    let one = abs_x.cmpeq(L::splat(1.0));
    let at_one = x.mul(L::splat(PIO2_HI)).add(x.mul(L::splat(PIO2_LO)));
    let y = L::select(one, at_one, y);

    let outside = abs_x.cmpgt(L::splat(1.0));
    // |x| > 1 is NaN (the domain error of ATen's `asin`/`acos`); a NaN input keeps its payload.
    let y = L::select(outside, L::splat(f32::NAN), y);

    L::select(nan, x.sub(x), y)
}

// Provenance: OpenLibm 0.8.7 src/e_acosf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn acos_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let abs_x = x.abs();
    let tiny = abs_x.cmple(L::splat(f32::from_bits(0x3280_0000)));
    let small = abs_x.cmplt(L::splat(0.5));

    let low = acos_small(x);
    let negative = x.cmplt(L::splat(0.0));
    let high_neg = acos_negative(x);
    let high_pos = acos_positive(x);
    let mut y = L::select(negative, high_neg, high_pos);

    y = L::select(small, low, y);
    y = L::select(tiny, L::splat(PIO2_HI).add(L::splat(PIO2_LO)), y);
    y = L::select(x.cmpeq(L::splat(1.0)), L::splat(0.0), y);
    y = L::select(
        x.cmpeq(L::splat(-1.0)),
        L::splat(PI).add(L::splat(PIO2_LO).mul(L::splat(2.0))),
        y,
    );

    let outside = abs_x.cmpgt(L::splat(1.0));
    // |x| > 1 is NaN (the domain error of ATen's `asin`/`acos`); a NaN input keeps its payload.
    let y = L::select(outside, L::splat(f32::NAN), y);

    L::select(nan, x.sub(x), y)
}

// Provenance: OpenLibm 0.8.7 src/e_asinf.c and e_acosf.c, pS0..pS2/qS1 (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn ratio<L: Lanes>(z: L) -> L {
    let p = z.mul(L::splat(PS0).add(z.mul(L::splat(PS1).add(z.mul(L::splat(PS2))))));
    let q = L::splat(1.0).add(z.mul(L::splat(QS1)));
    p.div(q)
}

// Provenance: OpenLibm 0.8.7 src/e_asinf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn asin_small<L: Lanes>(x: L) -> L {
    let t = x.mul(x);
    x.add(x.mul(ratio(t)))
}

// Provenance: OpenLibm 0.8.7 src/e_asinf.c rational and e_asin.c split reconstruction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn asin_complement<L: Lanes>(abs_x: L) -> L {
    let t = L::splat(1.0).sub(abs_x).mul(L::splat(0.5));
    let p = ratio(t);
    let s = t.sqrt();
    let two = L::splat(2.0);

    // Clear the low 12 bits of `sqrt` and put the residual in `c`, then
    // rebuild `π/2 - 2 asin(sqrt((1-|x|)/2))` from `π/4`, retaining the
    // square-root residual through the cancellation.
    let cleared = s.and_u32(0xffff_f000);
    let c = t.sub(cleared.mul(cleared)).div(s.add(cleared));
    let correction = two.mul(s.mul(p)).sub(L::splat(PIO2_LO).sub(two.mul(c)));
    let quarter = L::splat(PIO4_HI).sub(two.mul(cleared));
    L::splat(PIO4_HI).sub(correction.sub(quarter))
}

// Provenance: OpenLibm 0.8.7 src/e_acosf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn acos_small<L: Lanes>(x: L) -> L {
    let z = x.mul(x);
    let r = ratio(z);
    L::splat(PIO2_HI).sub(x.sub(L::splat(PIO2_LO).sub(x.mul(r))))
}

// Provenance: OpenLibm 0.8.7 src/e_acosf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn acos_negative<L: Lanes>(x: L) -> L {
    let z = L::splat(1.0).add(x).mul(L::splat(0.5));
    let s = z.sqrt();
    let w = ratio(z).mul(s).sub(L::splat(PIO2_LO));
    L::splat(PI).sub(s.add(w).mul(L::splat(2.0)))
}

// Provenance: OpenLibm 0.8.7 src/e_acosf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn acos_positive<L: Lanes>(x: L) -> L {
    let z = L::splat(1.0).sub(x).mul(L::splat(0.5));
    let s = z.sqrt();
    let df = s.and_u32(0xffff_f000);
    let c = z.sub(df.mul(df)).div(s.add(df));
    let w = ratio(z).mul(s).add(c);
    df.add(w).mul(L::splat(2.0))
}
