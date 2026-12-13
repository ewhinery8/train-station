//! Lane-generic `log` / `log2` / `log10` / `log1p` cores. No libm. ≤ 1 ULP F32.
//!
//! Structure follows openlibm/SunPro `e_log*f` / `s_log1pf` (coefficients +
//! mul/add association); lane bodies and ISA dispatch are ours.

#![allow(clippy::excessive_precision)]
#![allow(clippy::min_ident_chars)]

use crate::ops::shared::lanes::{LaneMask, Lanes};

/// Openlibm `ln2_hi`/`ln2_lo` (used by `log` / `log1p`).
const LN2_HI: f32 = 0.693_138_122_56;
const LN2_LO: f32 = 9.058_000_614_5e-6;
/// Openlibm `ivln2hi`/`ivln2lo` (coarse hi matches 12-bit truncate of `f−hfsq`).
const IVLN2_HI: f32 = 1.442_871_093_8;
const IVLN2_LO: f32 = -1.760_528_539_3e-4;
const IVLN10_HI: f32 = 0.434_326_171_88;
const IVLN10_LO: f32 = -3.168_997_136_5e-5;
const LOG10_2_HI: f32 = 0.301_029_205_32;
const LOG10_2_LO: f32 = 7.903_415_166_8e-7;
const LOG1P_TINY: f32 = 5.960_464_5e-8; // 2^-24
const HI_TRUNC: u32 = 0xffff_f000;
/// Openlibm log2/log10: `0x800000 - 0x3504f3` → addend `0x4afb0d`.
const SQRT2_MANT_GAP: u32 = 0x004a_fb0d;
const TWO25: f32 = 3.355_443_2e7;
/// `log1pf` primary entry: `1+x < √2+` and lower bound `√2/2−`.
const LOG1P_HI: f32 = 0.414_213_657_379_150_4; // 0x3ed413d0
const LOG1P_LO: f32 = -0.292_893_201_112_747_2; // 0xbe95f619
const LOG1P_HUGE: f32 = 3.355_443_2e7; // 0x5a000000

/// Openlibm `k_log1pf` / `e_logf` Lg coefficients (no FMA).
const KL1: f32 = 0.666_666_626_93;
const KL2: f32 = 0.400_009_721_52;
const KL3: f32 = 0.284_987_866_88;
const KL4: f32 = 0.242_790_788_41;

/// Openlibm `log1pf` Lp coefficients.
const LP1: f32 = 0.666_666_686_53;
const LP2: f32 = 0.400_000_005_96;
const LP3: f32 = 0.285_714_298_49;
const LP4: f32 = 0.222_221_985_46;
const LP5: f32 = 0.181_835_725_9;
const LP6: f32 = 0.153_138_384_22;
const LP7: f32 = 0.147_981_986_4;

/// Openlibm e_log*f reduction: mantissa in [√2/2, √2], unbiased exponent as f32.
// Provenance: OpenLibm 0.8.7 src/e_logf.c, e_log2f.c and e_log10f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(in crate::ops::shared) fn reduce_log_arg<L: Lanes>(x: L) -> (L, L) {
    let tiny = x.cmplt(L::splat(f32::from_bits(0x0080_0000)));
    let x = L::select(tiny, x.mul(L::splat(TWO25)), x);
    let k0 = L::select(tiny, L::splat(-25.0), L::splat(0.0));

    let hx_mant = x.and_u32(0x007f_ffff);
    let biased = x.and_u32(0x7f80_0000).shr_u32(23).i32_bits_to_f32();
    let k = biased.sub(L::splat(127.0)).add(k0);

    let trigger = hx_mant
        .add_i32_bits(L::splat(f32::from_bits(SQRT2_MANT_GAP)))
        .and_u32(0x0080_0000);
    let half = trigger.cmpne(L::splat(0.0));
    let m = L::select(
        half,
        hx_mant.or_u32(0x3f00_0000),
        hx_mant.or_u32(0x3f80_0000),
    );
    let k = k.add(L::select(half, L::splat(1.0), L::splat(0.0)));

    (m, k)
}

/// `s = f/(2+f)` on the reduced interval. One IEEE division.
#[inline(always)]
fn ratio_over_two_plus<L: Lanes>(f: L) -> L {
    f.div(L::splat(2.0).add(f))
}

/// `½f²` and `s·(½f²+R)` for the degree-4 openlibm kernel (mul/add).
// Provenance: OpenLibm 0.8.7 src/k_logf.h (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn k_log1p_rem<L: Lanes>(f: L) -> (L, L) {
    let s = ratio_over_two_plus(f);
    let z = s.mul(s);
    let w = z.mul(z);
    let t1 = w.mul(L::splat(KL2).add(w.mul(L::splat(KL4))));
    let t2 = z.mul(L::splat(KL1).add(w.mul(L::splat(KL3))));
    let r = t2.add(t1);

    let half_fsq = L::splat(0.5).mul(f).mul(f);
    (half_fsq, s.mul(half_fsq.add(r)))
}

/// Openlibm `e_logf` finish: `k·ln2 + ln(1+f)`.
// Provenance: OpenLibm 0.8.7 src/e_logf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log_from_mant<L: Lanes>(m: L, e: L) -> L {
    let f = m.sub(L::splat(1.0));
    let (half_fsq, rem) = k_log1p_rem(f);
    let inner = half_fsq.sub(rem.add(e.mul(L::splat(LN2_LO))));
    e.mul(L::splat(LN2_HI)).sub(inner.sub(f))
}

/// `hi+lo ≈ ln(m)` with 12-bit truncate for log2/log10 scale multiply.
// Provenance: OpenLibm 0.8.7 src/e_log2f.c and e_log10f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log_mant_hi_lo_ol<L: Lanes>(m: L) -> (L, L) {
    let f = m.sub(L::splat(1.0));
    let (half_fsq, rem) = k_log1p_rem(f);
    let hi = f.sub(half_fsq).and_u32(HI_TRUNC);
    let lo = f.sub(hi).sub(half_fsq).add(rem);
    (hi, lo)
}

// Provenance: OpenLibm 0.8.7 src/e_logf.c via log_from_mant (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn log_finite_positive<L: Lanes>(x: L) -> L {
    let (m, e) = reduce_log_arg(x);
    log_from_mant(m, e)
}

// Provenance: OpenLibm 0.8.7 src/e_log2f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log2_from_mant<L: Lanes>(m: L, e: L) -> L {
    let (hi, lo) = log_mant_hi_lo_ol(m);
    hi.add(lo)
        .mul(L::splat(IVLN2_LO))
        .add(lo.mul(L::splat(IVLN2_HI)))
        .add(hi.mul(L::splat(IVLN2_HI)))
        .add(e)
}

// Provenance: OpenLibm 0.8.7 src/e_log10f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log10_from_mant<L: Lanes>(m: L, e: L) -> L {
    let (hi, lo) = log_mant_hi_lo_ol(m);
    e.mul(L::splat(LOG10_2_LO))
        .add(hi.add(lo).mul(L::splat(IVLN10_LO)))
        .add(lo.mul(L::splat(IVLN10_HI)))
        .add(hi.mul(L::splat(IVLN10_HI)))
        .add(e.mul(L::splat(LOG10_2_HI)))
}

// Provenance: OpenLibm 0.8.7 src/e_logf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn log_lanes<L: Lanes>(x: L) -> L {
    let nan_in = x.cmpne(x);
    let neg = x.cmplt(L::splat(0.0));
    let zero = x.cmpeq(L::splat(0.0));
    let inf = x.cmpeq(L::splat(f32::INFINITY));

    let y = log_finite_positive(x);

    let y = L::select(inf, L::splat(f32::INFINITY), y);
    let y = L::select(zero, L::splat(f32::NEG_INFINITY), y);
    let y = L::select(neg, L::splat(f32::NAN), y);

    L::select(nan_in, x, y)
}

// Provenance: OpenLibm 0.8.7 src/e_log2f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn log2_lanes<L: Lanes>(x: L) -> L {
    let nan_in = x.cmpne(x);
    let neg = x.cmplt(L::splat(0.0));
    let zero = x.cmpeq(L::splat(0.0));
    let inf = x.cmpeq(L::splat(f32::INFINITY));

    let (m, e) = reduce_log_arg(x);
    let y = log2_from_mant(m, e);

    let y = L::select(inf, L::splat(f32::INFINITY), y);
    let y = L::select(zero, L::splat(f32::NEG_INFINITY), y);
    let y = L::select(neg, L::splat(f32::NAN), y);

    L::select(nan_in, x, y)
}

/// Odd-series coefficients of `log2(1+f) = s · Σ c_k s^{2k}`, `s = f/(2+f)`,
/// split so `hi + lo` recovers the f64 coefficient (`2/((2k+1) ln 2)`).
pub(in crate::ops::shared) const LOG2_TERMS: usize = 11;
pub(in crate::ops::shared) const LOG2_C_HI: [f32; LOG2_TERMS] = [
    f32::from_bits(0x4038_aa3b),
    f32::from_bits(0x3f76_384f),
    f32::from_bits(0x3f13_bb63),
    f32::from_bits(0x3ed3_0bb1),
    f32::from_bits(0x3ea4_258a),
    f32::from_bits(0x3e86_4d42),
    f32::from_bits(0x3e63_47ab),
    f32::from_bits(0x3e44_f9d9),
    f32::from_bits(0x3e2d_cd65),
    f32::from_bits(0x3e1b_81e1),
    f32::from_bits(0x3e0c_b276),
];
pub(in crate::ops::shared) const LOG2_C_LO: [f32; LOG2_TERMS] = [
    f32::from_bits(0x3325_7060),
    f32::from_bits(0xb1f1_7f00),
    f32::from_bits(0xb2f1_0640),
    f32::from_bits(0x3227_adee),
    f32::from_bits(0xb120_ff56),
    f32::from_bits(0x3219_4023),
    f32::from_bits(0x318d_3176),
    f32::from_bits(0xb196_b300),
    f32::from_bits(0xb111_781e),
    f32::from_bits(0xafb2_f002),
    f32::from_bits(0x315f_9292),
];

/// Canonical positive log2 as a rounded double-F32 pair. The reduction and
/// eleven literal coefficients are unchanged; every F64 multiply/add is separate.
/// Its complete local relative error is bounded by 7.2e-15, including coefficient
/// and series error, but excluding downstream power arithmetic and classification.
#[inline(always)]
pub(in crate::ops::shared) fn log2_positive_pair<L: Lanes>(x: L) -> (L, L) {
    const { assert!(L::WIDTH <= 32) };

    let (mantissa, exponent) = reduce_log_arg(x);
    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];

    // SAFETY: the compile-time width bound covers both initialized arrays.
    unsafe {
        mantissa.store(high.as_mut_ptr());
        exponent.store(low.as_mut_ptr());
    }

    let mut step = [0.0f64; 32];
    let mut square = [0.0f64; 32];

    for lane in 0..L::WIDTH {
        let offset = f64::from(high[lane]) - 1.0;
        step[lane] = offset / (2.0 + offset);
        square[lane] = step[lane] * step[lane];
    }

    let initial = f64::from(LOG2_C_HI[LOG2_TERMS - 1]) + f64::from(LOG2_C_LO[LOG2_TERMS - 1]);
    let mut polynomial = [initial; 32];
    for index in (0..LOG2_TERMS - 1).rev() {
        let coefficient = f64::from(LOG2_C_HI[index]) + f64::from(LOG2_C_LO[index]);
        for lane in 0..L::WIDTH {
            polynomial[lane] *= square[lane];
            polynomial[lane] += coefficient;
        }
    }

    for lane in 0..L::WIDTH {
        let logarithm = f64::from(low[lane]) + step[lane] * polynomial[lane];
        high[lane] = logarithm as f32;
        low[lane] = (logarithm - f64::from(high[lane])) as f32;
    }

    // SAFETY: both arrays contain every active lane; no inactive pointer is formed.
    unsafe { (L::load(high.as_ptr()), L::load(low.as_ptr())) }
}

/// `log2(x)` as `(hi, lo)`. Specials match [`log2_lanes`]; `lo` is zero there.
#[inline(always)]
pub(crate) fn log2_hi_lo<L: Lanes>(x: L) -> (L, L) {
    let (hi, lo) = log2_positive_pair(x);

    let nan_in = x.cmpne(x);
    let neg = x.cmplt(L::splat(0.0));
    let zero = x.cmpeq(L::splat(0.0));
    let inf = x.cmpeq(L::splat(f32::INFINITY));
    let special = nan_in.or(neg).or(zero).or(inf);

    let mut value = hi;
    value = L::select(inf, L::splat(f32::INFINITY), value);
    value = L::select(zero, L::splat(f32::NEG_INFINITY), value);
    value = L::select(neg, L::splat(f32::NAN), value);
    value = L::select(nan_in, x, value);

    (value, L::select(special, L::splat(0.0), lo))
}

// Provenance: OpenLibm 0.8.7 src/e_log10f.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn log10_lanes<L: Lanes>(x: L) -> L {
    let nan_in = x.cmpne(x);
    let neg = x.cmplt(L::splat(0.0));
    let zero = x.cmpeq(L::splat(0.0));
    let inf = x.cmpeq(L::splat(f32::INFINITY));

    let (m, e) = reduce_log_arg(x);
    let y = log10_from_mant(m, e);

    let y = L::select(inf, L::splat(f32::INFINITY), y);
    let y = L::select(zero, L::splat(f32::NEG_INFINITY), y);
    let y = L::select(neg, L::splat(f32::NAN), y);

    L::select(nan_in, x, y)
}

/// Degree-7 `log1p` remainder on `f` (openlibm Lp; mul/add).
// Provenance: OpenLibm 0.8.7 src/s_log1pf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log1p_poly_rem<L: Lanes>(f: L) -> (L, L) {
    let s = ratio_over_two_plus(f);
    let z = s.mul(s);
    let r = L::splat(LP1).add(z.mul(L::splat(LP2).add(z.mul(L::splat(LP3).add(z.mul(
        L::splat(LP4).add(z.mul(L::splat(LP5).add(z.mul(L::splat(LP6).add(z.mul(L::splat(LP7))))))),
    ))))));
    let r = z.mul(r);
    let half_fsq = L::splat(0.5).mul(f).mul(f);
    (half_fsq, s.mul(half_fsq.add(r)))
}

// Provenance: OpenLibm 0.8.7 src/s_log1pf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log1p_primary_y<L: Lanes>(x: L) -> L {
    let (half_fsq, rem) = log1p_poly_rem(x);
    x.sub(half_fsq.sub(rem))
}

/// General `log1p`: `u = 1+x` (or `u = x` when `|x|` is huge).
// Provenance: OpenLibm 0.8.7 src/s_log1pf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log1p_general_y<L: Lanes>(x: L) -> L {
    let huge = x.abs().cmpge(L::splat(LOG1P_HUGE));
    let u = L::select(huge, x, L::splat(1.0).add(x));
    let k_raw = u
        .and_u32(0x7f80_0000)
        .shr_u32(23)
        .i32_bits_to_f32()
        .sub(L::splat(127.0));

    let u_minus_x = u.sub(x);
    let c_pos = L::splat(1.0).sub(u_minus_x);
    let c_neg = x.sub(u.sub(L::splat(1.0)));
    let c = L::select(
        huge,
        L::splat(0.0),
        L::select(k_raw.cmpgt(L::splat(0.0)), c_pos, c_neg).div(u),
    );

    let (m, e) = reduce_log_arg(u);
    let f_u = m.sub(L::splat(1.0));
    let (half_fsq, rem) = log1p_poly_rem(f_u);
    let y_e0 = f_u.sub(half_fsq.sub(rem));
    let inner = half_fsq.sub(rem.add(e.mul(L::splat(LN2_LO))).add(c));
    let y_ek = e.mul(L::splat(LN2_HI)).sub(inner.sub(f_u));
    L::select(e.cmpeq(L::splat(0.0)), y_e0, y_ek)
}

// Provenance: OpenLibm 0.8.7 src/s_log1pf.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn log1p_lanes<L: Lanes>(x: L) -> L {
    let nan_in = x.cmpne(x);
    let pos_inf = x.cmpeq(L::splat(f32::INFINITY));
    let pole = x.cmpeq(L::splat(-1.0));
    let domain = x.cmplt(L::splat(-1.0));
    let ax = x.abs();
    let tiny = ax.cmplt(L::splat(LOG1P_TINY));
    let small = ax.cmplt(L::splat(f32::from_bits(0x3800_0000))); // 2^-15
    let small_y = x.sub(x.mul(x).mul(L::splat(0.5)));

    // openlibm primary: hx < 0x3ed413d0 and (hx>0 or hx≤0xbe95f619 as i32).
    // Signed bit order on negatives means hx≤0xbe95f619 ⇒ x ∈ [√2/2−1, 0).
    let in_primary = x
        .cmpgt(L::splat(0.0))
        .and(x.cmplt(L::splat(LOG1P_HI)))
        .or(x.cmpge(L::splat(LOG1P_LO)).and(x.cmplt(L::splat(0.0))));
    let outside = x
        .cmpeq(L::splat(0.0))
        .or(x.cmplt(L::splat(LOG1P_LO)))
        .or(x.cmpge(L::splat(LOG1P_HI)));

    let y = if !outside.any() {
        log1p_primary_y(x)
    } else if !in_primary.any() {
        log1p_general_y(x)
    } else {
        L::select(in_primary, log1p_primary_y(x), log1p_general_y(x))
    };

    let y = L::select(small, small_y, y);
    let y = L::select(tiny, x, y);
    let y = L::select(pos_inf, L::splat(f32::INFINITY), y);
    let y = L::select(pole, L::splat(f32::NEG_INFINITY), y);
    let y = L::select(domain, L::splat(f32::NAN), y);

    L::select(nan_in, x, y)
}
