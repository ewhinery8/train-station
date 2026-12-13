//! `atan` / `atan2` on `Lanes`. fdlibm `atanf` / `atan2f` rounding, no libm.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::min_ident_chars)]
#![allow(clippy::too_many_arguments)]

use super::trig::flip_sign;
use crate::ops::shared::lanes::{LaneMask, Lanes};

const ATAN_HI: [u32; 4] = [0x3eed_6338, 0x3f49_0fda, 0x3f7b_985e, 0x3fc9_0fda];
const ATAN_LO: [u32; 4] = [0x31ac_3769, 0x3322_2168, 0x3314_0fb4, 0x33a2_2168];
const AT: [u32; 5] = [
    0x3eaa_aaa9,
    0xbe4c_ca98,
    0x3e11_f50d,
    0xbdda_1247,
    0x3d7c_ac25,
];

// Provenance: OpenLibm 0.8.7 src/s_atanf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn atan_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let negative = x.shr_u32(31).i32_bits_to_f32().cmpeq(L::splat(1.0));
    let abs_x = x.abs();
    let huge = abs_x.cmpge(L::splat(f32::from_bits(0x4c80_0000)));
    let tiny = abs_x.cmplt(L::splat(f32::from_bits(0x3980_0000)));

    let (reduced, id) = atan_reduce(abs_x);
    let small_poly = atan_poly(x);
    let direct = x.sub(x.mul(small_poly));
    let poly = atan_poly(reduced);
    let corrected = atan_correct(reduced, poly, id);

    let small = abs_x.cmplt(L::splat(f32::from_bits(0x3ee0_0000)));
    let signed = L::select(negative, corrected.neg(), corrected);
    let mut y = L::select(small, direct, signed);
    let hi = L::splat(f32::from_bits(ATAN_HI[3])).add(L::splat(f32::from_bits(ATAN_LO[3])));
    y = L::select(huge, L::select(negative, hi.neg(), hi), y);
    y = L::select(tiny, x, y);

    L::select(nan, x.add(x), y)
}

// Provenance: OpenLibm 0.8.7 src/s_atanf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn atan_reduce<L: Lanes>(abs_x: L) -> (L, L) {
    let two = L::splat(2.0);
    let one = L::splat(1.0);
    let t0 = abs_x.mul(two).sub(one).div(abs_x.add(two));
    let t1 = abs_x.sub(one).div(abs_x.add(one));
    let three_halves = L::splat(1.5);
    let t2 = abs_x
        .sub(three_halves)
        .div(one.add(abs_x.mul(three_halves)));
    let t3 = L::splat(-1.0).div(abs_x);

    let mid = abs_x.cmplt(L::splat(f32::from_bits(0x3f98_0000)));
    let low = abs_x.cmplt(L::splat(f32::from_bits(0x3f30_0000)));
    let under = abs_x.cmplt(L::splat(f32::from_bits(0x401c_0000)));

    let mut reduced = t3;
    let mut id = L::splat(3.0);
    reduced = L::select(under, t2, reduced);
    id = L::select(under, L::splat(2.0), id);
    reduced = L::select(mid, t1, reduced);
    id = L::select(mid, L::splat(1.0), id);
    reduced = L::select(mid.and(low), t0, reduced);
    id = L::select(mid.and(low), L::splat(0.0), id);

    (reduced, id)
}

// Provenance: OpenLibm 0.8.7 src/s_atanf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn atan_poly<L: Lanes>(reduced: L) -> L {
    let z = reduced.mul(reduced);
    let w = z.mul(z);
    let a = |index: usize| L::splat(f32::from_bits(AT[index]));
    let s1 = z.mul(a(0).add(w.mul(a(2).add(w.mul(a(4))))));
    let s2 = w.mul(a(1).add(w.mul(a(3))));
    s1.add(s2)
}

// Provenance: OpenLibm 0.8.7 src/s_atanf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn atan_correct<L: Lanes>(reduced: L, poly: L, id: L) -> L {
    let mut hi = L::splat(f32::from_bits(ATAN_HI[3]));
    let mut lo = L::splat(f32::from_bits(ATAN_LO[3]));

    for index in (0..3).rev() {
        let here = id.cmpeq(L::splat(index as f32));
        hi = L::select(here, L::splat(f32::from_bits(ATAN_HI[index])), hi);
        lo = L::select(here, L::splat(f32::from_bits(ATAN_LO[index])), lo);
    }

    hi.sub(reduced.mul(poly).sub(lo).sub(reduced))
}

const PI_OVER_4: f32 = f32::from_bits(0x3f49_0fdb);
const PI_OVER_2: f32 = f32::from_bits(0x3fc9_0fdb);
const PI: f32 = f32::from_bits(0x4049_0fdb);
const PI_LO: f32 = f32::from_bits(0xb3bb_bd2e);

/// C99 `atan2(y, x)` on F32, including signed zeros and infinities.
// Provenance: OpenLibm 0.8.7 src/e_atan2f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn atan2_lanes<L: Lanes>(y: L, x: L) -> L {
    let nan = x.cmpne(x).or(y.cmpne(y));
    let abs_x = x.abs();
    let abs_y = y.abs();
    let y_neg = y.shr_u32(31).i32_bits_to_f32().cmpeq(L::splat(1.0));
    let x_neg = x.shr_u32(31).i32_bits_to_f32().cmpeq(L::splat(1.0));
    let y_zero = abs_y.cmpeq(L::splat(0.0));
    let x_zero = abs_x.cmpeq(L::splat(0.0));
    let x_inf = abs_x.cmpeq(L::splat(f32::INFINITY));
    let y_inf = abs_y.cmpeq(L::splat(f32::INFINITY));

    let mut z = atan_lanes(abs_y.div(abs_x));
    let k = exponent_gap(abs_y, abs_x);
    let steep = k.cmpgt(L::splat(26.0));

    z = L::select(
        steep,
        L::splat(PI_OVER_2).add(L::splat(0.5).mul(L::splat(PI_LO))),
        z,
    );
    let flat_neg = k.cmplt(L::splat(-26.0)).and(x_neg);
    z = L::select(flat_neg, L::splat(0.0), z);

    z = quadrant(z, y_neg, x_neg);
    z = zero_and_inf(z, y, y_neg, x_neg, y_zero, x_zero, y_inf, x_inf);

    L::select(nan, x.add(y), z)
}

// Provenance: OpenLibm 0.8.7 src/e_atan2f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn exponent_gap<L: Lanes>(abs_y: L, abs_x: L) -> L {
    let one = L::splat(f32::from_bits(1));
    let diff = abs_y.add_i32_bits(abs_x.xor_u32(0xffff_ffff).add_i32_bits(one));
    let logical = diff.shr_u32(23);
    let negative = diff.shr_u32(31).i32_bits_to_f32().cmpeq(L::splat(1.0));
    let filled = L::select(negative, logical.or_u32(0xffff_fe00), logical);
    filled.i32_bits_to_f32()
}

// Provenance: OpenLibm 0.8.7 src/e_atan2f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn quadrant<L: Lanes>(z: L, y_neg: L::Mask, x_neg: L::Mask) -> L {
    let pi = L::splat(PI);
    let lo = L::splat(PI_LO);
    let positive_x = L::select(y_neg, z.neg(), z);
    let negative_x = L::select(y_neg, z.sub(lo).sub(pi), pi.sub(z.sub(lo)));
    L::select(x_neg, negative_x, positive_x)
}

// Provenance: OpenLibm 0.8.7 src/e_atan2f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn zero_and_inf<L: Lanes>(
    z: L,
    y: L,
    y_neg: L::Mask,
    x_neg: L::Mask,
    y_zero: L::Mask,
    x_zero: L::Mask,
    y_inf: L::Mask,
    x_inf: L::Mask,
) -> L {
    let pi = L::splat(PI);
    let half = L::splat(PI_OVER_2);
    let quarter = L::splat(PI_OVER_4);
    let tiny = L::splat(1.0e-30);

    let mut out = L::select(y_inf, flip_sign(half, y), z);
    let x_only = flip_sign(L::select(x_neg, pi, L::splat(0.0)), y);
    out = L::select(x_inf, x_only, out);
    let quarter = L::select(x_neg, quarter.mul(L::splat(3.0)), quarter);
    out = L::select(x_inf.and(y_inf), flip_sign(quarter, y), out);
    out = L::select(x_zero, flip_sign(half, y), out);
    let pi_signed = L::select(y_neg, pi.neg().sub(tiny), pi.add(tiny));

    L::select(y_zero, L::select(x_neg, pi_signed, y), out)
}

/// Seeded `∂/∂y`. The seed divides with the partial so a flushed slope is not
/// multiplied afterwards. A unit seed is the partial itself.
#[inline(always)]
pub(crate) fn atan2_seeded_dy<L: Lanes>(seed: L, y: L, x: L) -> L {
    atan2_seeded(seed, y, x, true)
}

/// Seeded `∂/∂x`.
#[inline(always)]
pub(crate) fn atan2_seeded_dx<L: Lanes>(seed: L, y: L, x: L) -> L {
    atan2_seeded(seed, y, x, false)
}

/// Quotients below `2^-100` leave the compensated path: its correction term is
/// then within 24 bits of the subnormal range and loses its rounding gain
/// (`2^-110` already reaches 3 ULP in the sweep).
const QUOTIENT_FLOOR: f32 = f32::from_bits(0x0d80_0000);

/// `x² + y²` as an unevaluated sum `(hi, lo)`. Both squares and the addition
/// keep their rounding error, so `hi + lo` is the exact sum to about `2^-48`.
#[inline(always)]
fn square_sum<L: Lanes>(x: L, y: L) -> (L, L) {
    let p = x.mul(x);
    let p_error = x.fma(x, p.neg());
    let q = y.mul(y);
    let q_error = y.fma(y, q.neg());
    let hi = p.add(q);
    let q_part = hi.sub(p);
    let add_error = p.sub(hi.sub(q_part)).add(q.sub(q_part));
    (hi, add_error.add(p_error.add(q_error)))
}

/// `seed * num / (x² + y²)` with one rounded quotient and one seed product.
///
/// The denominator is the exact sum `hi + lo`. One reciprocal, one FMA
/// remainder against `hi` and one against `lo` turn `num * (1/hi)` into the
/// correctly rounded `num / (hi + lo)` (measured: at most 1 ULP after the seed
/// product over 4e7 random pairs, against 3 ULP for the earlier five-rounding
/// form). f64 is used only where an f32 intermediate is not meaningful:
/// a denominator that overflows, flushes, or is not normal, and a nonzero
/// quotient below [`QUOTIENT_FLOOR`] that a large seed would rescue. Finite operands keep
/// that accuracy where ATen's rounded reciprocal overflows or flushes to a zero gradient;
/// a NaN or infinite operand and the origin follow ATen's arithmetic exactly.
#[inline(always)]
fn atan2_seeded<L: Lanes>(seed: L, y: L, x: L, for_y: bool) -> L {
    let ax = x.abs();
    let ay = y.abs();
    let invalid = y
        .cmpne(y)
        .or(x.cmpne(x))
        .or(ax.cmpeq(L::splat(f32::INFINITY)))
        .or(ay.cmpeq(L::splat(f32::INFINITY)))
        .or(ax.cmpeq(L::splat(0.0)).and(ay.cmpeq(L::splat(0.0))));

    let num = if for_y { x } else { y.neg() };
    let (den, den_error) = square_sum(x, y);
    let reciprocal = L::splat(1.0).div(den);
    let quotient = num.mul(reciprocal);
    let remainder = quotient.neg().fma(den, num);
    let remainder = quotient.neg().fma(den_error, remainder);

    let num_zero = num.cmpeq(L::splat(0.0));
    // A zero numerator keeps its sign through `quotient`; adding `+0` would not.
    let corrected = L::select(num_zero, quotient, quotient.add(remainder.mul(reciprocal)));
    let direct = seed.mul(corrected);

    let scale = L::select(ax.cmpge(ay), ax, ay);
    let outside = scale.cmpne(L::splat(0.0)).and(
        scale
            .cmplt(L::splat(1.0e-18))
            .or(scale.cmpgt(L::splat(1.0e18))),
    );
    let flushed = num
        .cmpne(L::splat(0.0))
        .and(quotient.abs().cmplt(L::splat(QUOTIENT_FLOOR)));
    let den_bad = den
        .cmpne(den)
        .or(den.cmpeq(L::splat(f32::INFINITY)))
        .or(den.cmpeq(L::splat(0.0)))
        .or(outside)
        .or(flushed);

    let finite = if den_bad.any() {
        L::select(den_bad, atan2_wide(seed, y, x, for_y), direct)
    } else {
        direct
    };

    if invalid.any() {
        // ATen's own arithmetic: `(seed * num) * recip`, `recip = 1 / (x * x + y * y)` rounded
        // per step with a zero denominator masked to a zero reciprocal. An infinite operand
        // gives a signed zero or NaN, the origin a signed zero.
        let masked = L::select(den.cmpeq(L::splat(0.0)), L::splat(0.0), reciprocal);
        L::select(invalid, seed.mul(num).mul(masked), finite)
    } else {
        finite
    }
}

#[inline(never)]
fn atan2_wide<L: Lanes>(seed: L, y: L, x: L, for_y: bool) -> L {
    const { assert!(L::WIDTH <= 32) };

    let mut seeds = [0.0f32; 32];
    let mut ys = [0.0f32; 32];
    let mut xs = [0.0f32; 32];
    let mut output = [0.0f32; 32];

    // SAFETY: each store covers `WIDTH` lanes, and every lane is written below.
    unsafe {
        seed.store(seeds.as_mut_ptr());
        y.store(ys.as_mut_ptr());
        x.store(xs.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let factor = f64::from(seeds[lane]);
        let ordinate = f64::from(ys[lane]);
        let abscissa = f64::from(xs[lane]);
        let numerator = if for_y { abscissa } else { -ordinate };
        let denominator = abscissa * abscissa + ordinate * ordinate;
        output[lane] = (factor * numerator / denominator) as f32;
    }

    // SAFETY: `output` holds one f32 per lane.
    unsafe { L::load(output.as_ptr()) }
}
