//! `erf` / `erfc` on `Lanes`. fdlibm `erff` / `erfcf` polynomials, `exp_lanes`.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::min_ident_chars)]

use super::exp::exp_lanes;
use crate::ops::shared::lanes::{LaneMask, Lanes};

const EFX: f32 = f32::from_bits(0x3e03_75d4);
const EFX8: f32 = f32::from_bits(0x3f83_75d4);
const ERX: f32 = f32::from_bits(0x3f57_bb00);
const TINY: f32 = 1.0e-30;

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn erf_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let abs_x = x.abs();
    let neg = x.cmplt(L::splat(0.0));

    let low = erf_low(x, abs_x);
    let mid = erf_mid(abs_x, neg);
    let high = erf_tail(abs_x, neg);

    let mut y = L::select(abs_x.cmplt(L::splat(f32::from_bits(0x3f58_0000))), low, mid);
    y = L::select(abs_x.cmpge(L::splat(f32::from_bits(0x3fa0_0000))), high, y);

    let saturated = abs_x.cmpge(L::splat(f32::from_bits(0x4080_0000)));
    let one = L::select(
        neg,
        L::splat(TINY).sub(L::splat(1.0)),
        L::splat(1.0).sub(L::splat(TINY)),
    );
    y = L::select(saturated, one, y);

    let inf = abs_x.cmpeq(L::splat(f32::INFINITY));
    y = L::select(inf, L::select(neg, L::splat(-1.0), L::splat(1.0)), y);

    L::select(nan, x, y)
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
pub(crate) fn erfc_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let abs_x = x.abs();
    let neg = x.cmplt(L::splat(0.0));

    let low = erfc_low(x, abs_x);
    let mid = erfc_rational(abs_x);
    let high = erfc_asymptotic(abs_x);

    let mut y = L::select(
        abs_x.cmplt(L::splat(f32::from_bits(0x3fa0_0000))),
        mid,
        high,
    );
    y = L::select(neg, L::splat(2.0).sub(y), y);
    y = L::select(abs_x.cmplt(L::splat(f32::from_bits(0x3f58_0000))), low, y);

    let huge = abs_x.cmpge(L::splat(f32::from_bits(0x41e0_0000)));
    y = L::select(huge, L::select(neg, L::splat(2.0), L::splat(0.0)), y);

    L::select(nan, x, y)
}

/// `seed * (2/sqrt(π)) exp(-x²)`, formed in f64 and rounded once. An f32
/// `exp` of the rounded square times the rounded constant was 3 ULP on
/// `team4_grad`, and an f32 slope that is subnormal or flushed loses the seed
/// product (`erf(10.2025)` times a seed of `1e10` was 2x too large).
#[inline(always)]
pub(crate) fn erf_seeded_lanes<L: Lanes>(seed: L, x: L) -> L {
    map_pair(seed, x, |factor, sample| factor * erf_density_f64(sample))
}

fn erf_density_f64(x: f64) -> f64 {
    let slope = (2.0 / std::f64::consts::PI.sqrt()) * exp_neg_f64(x * x);
    if x.is_finite() {
        slope
    } else if x.is_nan() {
        x
    } else {
        0.0
    }
}

/// `exp(-magnitude)` for `magnitude >= 0`, without a data-dependent branch so a
/// lane loop of it vectorizes (the early-return form ran 3.5x slower on `tanh`).
///
/// Past 700 the result is exactly zero. `exp(-700)` is already near `1e-304`, so
/// any finite f32 seed times the exact value rounds to the same f32 zero, and an
/// infinite seed gives NaN there as it did before the branch was removed. NaN
/// takes the series on the clamp; the callers select their own NaN lane.
pub(crate) fn exp_neg_f64(magnitude: f64) -> f64 {
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_0000_0000);
    const LIMIT: f64 = 700.0;

    let exponent = -magnitude.min(LIMIT);
    let n = (exponent * std::f64::consts::LOG2_E).round();
    let reduced = (exponent - n * LN2_HI) - n * LN2_LO;

    let mut term = 1.0;
    let mut sum = 1.0;
    for index in 1..20 {
        term *= reduced / f64::from(index);
        sum += term;
    }

    // `sum` is in `[0.7, 1.5]` and `n >= -1010`, so adding `n` to the exponent field is exact.
    let value = f64::from_bits(sum.to_bits().wrapping_add((n as i64 as u64) << 52));

    if magnitude > LIMIT { 0.0 } else { value }
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erf_low<L: Lanes>(x: L, abs_x: L) -> L {
    let very = abs_x.cmplt(L::splat(f32::from_bits(0x0400_0000)));
    let small = abs_x.cmplt(L::splat(f32::from_bits(0x3880_0000)));

    let guarded = x
        .mul(L::splat(8.0))
        .add(L::splat(EFX8).mul(x))
        .mul(L::splat(0.125));
    let linear = x.add(L::splat(EFX).mul(x));

    let z = x.mul(x);
    let y = pp(z).div(qq(z));
    let full = x.add(x.mul(y));

    let out = L::select(small, linear, full);
    L::select(very, guarded, out)
}

/// fdlibm `erfcf` on `|x| < 0.84375`, evaluated in f64 and rounded once.
/// The same rational in f32 is 2 ULP on about `(0.813, 0.844)`.
// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erfc_low<L: Lanes>(x: L, abs_x: L) -> L {
    let tiny = abs_x.cmplt(L::splat(f32::from_bits(0x2380_0000)));
    let y = map_f64(x, erfc_low_f64);
    L::select(tiny, L::splat(1.0).sub(x), y)
}

/// fdlibm `erfc1` on `[0.84375, 1.25)`, f64 evaluation, one f32 rounding.
// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erfc_rational<L: Lanes>(abs_x: L) -> L {
    map_f64(abs_x, erfc_rational_f64)
}

/// fdlibm `erfc2` for `|x| >= 1.25`. f64 `exp(-x^2 + R/S - 0.5625) / x`, one rounding.
/// An f32 product of two `exp` calls was 2–3 ULP and flushed the subnormal tail to zero.
// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erfc_asymptotic<L: Lanes>(abs_x: L) -> L {
    map_f64(abs_x, erfc_asymptotic_f64)
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erf_mid<L: Lanes>(abs_x: L, neg: L::Mask) -> L {
    let s = abs_x.sub(L::splat(1.0));
    let y = pa(s).div(qa(s));
    let pos = L::splat(ERX).add(y);
    L::select(neg, pos.neg(), pos)
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn erf_tail<L: Lanes>(abs_x: L, neg: L::Mask) -> L {
    let s = L::splat(1.0).div(abs_x.mul(abs_x));
    let split = abs_x.cmplt(L::splat(f32::from_bits(0x4036_db6e)));
    let ratio = L::select(split, ra(s).div(sa(s)), rb(s).div(sb(s)));

    let z = abs_x.and_u32(0xffff_e000);
    let head = exp_lanes(z.mul(z).neg().sub(L::splat(0.5625)));
    let tail = exp_lanes(z.sub(abs_x).mul(z.add(abs_x)).add(ratio));
    let r = head.mul(tail).div(abs_x);

    let pos = L::splat(1.0).sub(r);
    L::select(neg, r.sub(L::splat(1.0)), pos)
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn pp<L: Lanes>(z: L) -> L {
    horner(z, &[0x3e03_75d4, 0xbeac_0c2d, 0xbaf4_228f])
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn qq<L: Lanes>(z: L) -> L {
    L::splat(1.0).add(z.mul(horner(z, &[0x3e9f_e8f8, 0x3cb1_013a, 0xbb02_5313])))
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn pa<L: Lanes>(s: L) -> L {
    horner(s, &[0x3674_e811, 0x3ed4_8942, 0xbe29_24ee, 0x3de3_2723])
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn qa<L: Lanes>(s: L) -> L {
    L::splat(1.0).add(s.mul(horner(
        s,
        &[0x3f1a_218c, 0x3f09_3304, 0x3e2c_9f37, 0x3d66_44f9],
    )))
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn ra<L: Lanes>(s: L) -> L {
    horner(s, &[0xbc21_bb59, 0xbf0d_b91e, 0xc00b_41d0, 0xbfb7_6216])
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn sa<L: Lanes>(s: L) -> L {
    L::splat(1.0).add(s.mul(horner(
        s,
        &[0x40ae_b7f2, 0x40d6_55dc, 0x3fb7_2f4c, 0xbd6c_8084],
    )))
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn rb<L: Lanes>(s: L) -> L {
    horner(
        s,
        &[
            0xbc21_a092,
            0xbf20_0b39,
            0xc0c5_478b,
            0xc185_5b85,
            0xc118_9a30,
        ],
    )
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, adapted ranges/fits (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn sb<L: Lanes>(s: L) -> L {
    L::splat(1.0).add(s.mul(horner(
        s,
        &[0x414b_040e, 0x4234_bc5e, 0x423d_1fc4, 0x410e_e2a5],
    )))
}

#[inline(always)]
fn horner<L: Lanes>(z: L, bits: &[u32]) -> L {
    let mut acc = L::splat(f32::from_bits(bits[bits.len() - 1]));
    for index in (0..bits.len() - 1).rev() {
        acc = acc.mul(z).add(L::splat(f32::from_bits(bits[index])));
    }
    acc
}

#[inline(always)]
pub(crate) fn is_finite<L: Lanes>(value: L) -> L::Mask {
    value
        .cmpeq(value)
        .and(value.abs().cmpne(L::splat(f32::INFINITY)))
}

/// Apply `each` per lane in f64 and round to f32 once. Not libm.
#[inline(always)]
fn map_f64<L: Lanes>(value: L, each: impl Fn(f64) -> f64) -> L {
    const { assert!(L::WIDTH <= 32) };

    let mut input = [0.0f32; 32];
    let mut output = [0.0f32; 32];

    // SAFETY: the width bound covers both arrays, and every active lane is written.
    unsafe { value.store(input.as_mut_ptr()) };

    for lane in 0..L::WIDTH {
        output[lane] = each(f64::from(input[lane])) as f32;
    }

    // SAFETY: `output` holds one f32 per active lane.
    unsafe { L::load(output.as_ptr()) }
}

/// Apply `each` to each lane pair in f64 and round to f32 once. Not libm.
#[inline(always)]
pub(crate) fn map_pair<L: Lanes>(left: L, right: L, each: impl Fn(f64, f64) -> f64) -> L {
    const { assert!(L::WIDTH <= 32) };

    let mut first = [0.0f32; 32];
    let mut second = [0.0f32; 32];
    let mut output = [0.0f32; 32];

    // SAFETY: both stores cover `WIDTH` lanes, and every lane is written below.
    unsafe {
        left.store(first.as_mut_ptr());
        right.store(second.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        output[lane] = each(f64::from(first[lane]), f64::from(second[lane])) as f32;
    }

    // SAFETY: `output` holds one f32 per lane.
    unsafe { L::load(output.as_ptr()) }
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
fn erfc_low_f64(x: f64) -> f64 {
    let z = x * x;
    let y = horner_f64(z, ERFC_PP) / (1.0 + z * horner_f64(z, ERFC_QQ));

    if x < f64::from(f32::from_bits(0x3e80_0000)) {
        1.0 - (x + x * y)
    } else {
        0.5 - (x * y + (x - 0.5))
    }
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
fn erfc_rational_f64(abs_x: f64) -> f64 {
    let s = abs_x - 1.0;
    let numerator = horner_f64(s, ERFC_PA);
    let denominator = 1.0 + s * horner_f64(s, ERFC_QA);
    (1.0 - f64::from(f32::from_bits(0x3f58_560b))) - numerator / denominator
}

// Provenance: OpenLibm 0.8.7 src/s_erff.c, erfcf ranges/coefficients (Sun); see THIRD-PARTY-NOTICES.md.
fn erfc_asymptotic_f64(abs_x: f64) -> f64 {
    let x32 = abs_x as f32;
    let s = f64::from(1.0f32 / (x32 * x32));

    let (numer, denom) = if x32.to_bits() < 0x4036_db6d {
        (ERFC_RA, ERFC_SA)
    } else {
        (ERFC_RB, ERFC_SB)
    };

    let ratio = horner_f64(s, numer) / (1.0 + s * horner_f64(s, denom));
    let ratio = f64::from(ratio as f32);
    exp_f64(-abs_x * abs_x + ratio - 0.5625) / abs_x
}

fn horner_f64(z: f64, bits: &[u32]) -> f64 {
    let mut acc = f64::from(f32::from_bits(bits[bits.len() - 1]));
    for index in (0..bits.len() - 1).rev() {
        acc = acc * z + f64::from(f32::from_bits(bits[index]));
    }
    acc
}

/// Taylor `exp` after a Cody–Waite split of `ln2`. Accurate well below 1 ULP of f32.
fn exp_f64(exponent: f64) -> f64 {
    if !exponent.is_finite() {
        return exponent;
    }

    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_0000_0000);
    let n = (exponent * std::f64::consts::LOG2_E).round();
    let reduced = (exponent - n * LN2_HI) - n * LN2_LO;

    let mut term = 1.0;
    let mut sum = 1.0;
    let mut index = 1.0;
    while index < 20.0 {
        term *= reduced / index;
        sum += term;
        index += 1.0;
    }

    scale_pow2_f64(sum, n as i32)
}

/// Same series, with exponents that do not fit in `i32` saturated.
/// `n as i32` would wrap and publish a finite value for a huge magnitude.
pub(crate) fn exp_f64_extended(exponent: f64) -> f64 {
    if exponent.is_finite() {
        let n = (exponent * std::f64::consts::LOG2_E).round();
        if n >= 4096.0 {
            return f64::INFINITY;
        }
        if n <= -4096.0 {
            return 0.0;
        }
    }
    exp_f64(exponent)
}

fn scale_pow2_f64(value: f64, power: i32) -> f64 {
    if value == 0.0 || !value.is_finite() {
        return value;
    }

    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 + power;

    if exponent >= 0x7ff {
        return f64::INFINITY.copysign(value);
    }
    if exponent <= 0 {
        return 0.0_f64.copysign(value);
    }

    f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | ((exponent as u64) << 52))
}

const ERFC_PP: &[u32] = &[
    0x3e03_75d4,
    0xbea6_6beb,
    0xbce9_528f,
    0xbbbd_1489,
    0xb7c7_56b1,
];
const ERFC_QQ: &[u32] = &[
    0x3ecb_bbce,
    0x3d85_2a63,
    0x3ba6_8116,
    0x390a_ee49,
    0xb684_e21a,
];
const ERFC_PA: &[u32] = &[
    0xbb1a_cdc6,
    0x3ed4_6805,
    0xbebe_9208,
    0x3ea2_fe54,
    0xbde3_1cc2,
    0x3d11_51b3,
    0xbb0d_f9c0,
];
const ERFC_QA: &[u32] = &[
    0x3dd9_f331,
    0x3f0a_5785,
    0x3d93_1ae7,
    0x3e01_3307,
    0x3c5f_6e13,
    0x3c44_5aa3,
];
const ERFC_RA: &[u32] = &[
    0xbc21_a093,
    0xbf31_a0b7,
    0xc128_f022,
    0xc279_8057,
    0xc322_658c,
    0xc338_9ae7,
    0xc2a2_932b,
    0xc11d_077e,
];
const ERFC_SA: &[u32] = &[
    0x419d_35ce,
    0x4309_a863,
    0x43d9_486f,
    0x4421_58c9,
    0x43d6_810b,
    0x42d9_451f,
    0x40d2_3f7c,
    0xbd77_7f97,
];
const ERFC_RB: &[u32] = &[
    0xbc21_a092,
    0xbf4c_9dd4,
    0xc18e_104b,
    0xc320_a2ea,
    0xc41f_6441,
    0xc480_230b,
    0xc3f1_c275,
];
const ERFC_SB: &[u32] = &[
    0x41f2_b459,
    0x43a2_e571,
    0x44c0_1759,
    0x4547_fdbb,
    0x451f_90ce,
    0x43ed_43a7,
    0xc1b3_8712,
];
