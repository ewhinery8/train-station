//! Hyperbolic functions on `Lanes`, via `expm1` and `log1p`.

#![allow(clippy::excessive_precision)]
#![allow(clippy::min_ident_chars)]
#![allow(clippy::too_many_arguments)]

use super::erf::{exp_f64_extended, exp_neg_f64, is_finite, map_pair};
use super::exp::{exp_lanes, expm1_lanes};
use super::log::{log_lanes, log1p_lanes};
use super::trig::flip_sign;
use crate::ops::shared::lanes::{LaneMask, Lanes};

const LN2_HI: f32 = 0.693_138_122_56;
const LN2_LO: f32 = 9.058_000_614_5e-6;
const LARGE: f32 = 1.0e18;
/// `235 * ln2`, so `exp(x - kln2) * 2^234` is `exp(x)/2` without an early overflow.
const KLN2: f32 = f32::from_bits(0x4322_e3bc);
const EXPO_SCALE: f32 = f32::from_bits(0x7a00_0000);
/// `exp` overflows here; `sinh`/`cosh` stay finite until about `ln2` later.
const EXP_OVERFLOW: f32 = f32::from_bits(0x42b1_7218);
/// `|x|` below this uses the odd polynomial. `log1p` is 2 ULP near `0.12` and `1.12`.
const ASINH_POLY_LIMIT: f32 = f32::from_bits(0x3fa0_0000);
const ASINH_C0: f32 = f32::from_bits(0x38c0_266e);
const ASINH_C1: f32 = f32::from_bits(0xba52_cc39);
const ASINH_C2: f32 = f32::from_bits(0x3b52_421f);
const ASINH_C3: f32 = f32::from_bits(0xbc01_cf03);
const ASINH_C4: f32 = f32::from_bits(0x3c69_323f);
const ASINH_C5: f32 = f32::from_bits(0xbcae_907d);
const ASINH_C6: f32 = f32::from_bits(0x3cf7_1a02);
const ASINH_C7: f32 = f32::from_bits(0xbd36_c2e4);
const ASINH_C8: f32 = f32::from_bits(0x3d99_9915);
const ASINH_C9: f32 = f32::from_bits(0xbe2a_aaaa);
/// `x` below this uses `sqrt(2(x-1))` times a degree-7 correction. `log1p` is 2 ULP on `(1, 1.4)`.
const ACOSH_POLY_LIMIT: f32 = f32::from_bits(0x3fb3_3333);
const ACOSH_C0: f32 = f32::from_bits(0xba98_c525);
const ACOSH_C1: f32 = f32::from_bits(0x3afa_5a12);
const ACOSH_C2: f32 = f32::from_bits(0xba8e_8834);
const ACOSH_C3: f32 = f32::from_bits(0xb974_03dd);
const ACOSH_C4: f32 = f32::from_bits(0x3aed_a3cb);
const ACOSH_C5: f32 = f32::from_bits(0xbbb6_9764);
const ACOSH_C6: f32 = f32::from_bits(0x3c99_98e4);
const ACOSH_C7: f32 = f32::from_bits(0xbdaa_aaaa);
/// `|x|` below this uses the odd polynomial. `log1p` is 2 ULP on about `(0.004, 0.46)`.
const ATANH_POLY_LIMIT: f32 = 0.5;
const ATANH_C0: f32 = f32::from_bits(0x3e1f_7778);
const ATANH_C1: f32 = f32::from_bits(0x3d87_772a);
const ATANH_C2: f32 = f32::from_bits(0x3dea_4c7d);
const ATANH_C3: f32 = f32::from_bits(0x3e12_1844);
const ATANH_C4: f32 = f32::from_bits(0x3e4c_cdb6);
const ATANH_C5: f32 = f32::from_bits(0x3eaa_aaab);

/// `exp(x)/2` for `x` above the `exp` overflow gate.
#[inline(always)]
fn half_exp<L: Lanes>(x: L) -> L {
    let scale = L::splat(EXPO_SCALE);
    exp_lanes(x.sub(L::splat(KLN2))).mul(scale).mul(scale)
}

/// `asinh(x) = x + x^3 P(x^2)` for `|x| < 1.25`.
#[inline(always)]
fn asinh_poly<L: Lanes>(abs_x: L) -> L {
    let z = abs_x.mul(abs_x);
    let acc = L::splat(ASINH_C0)
        .mul(z)
        .add(L::splat(ASINH_C1))
        .mul(z)
        .add(L::splat(ASINH_C2))
        .mul(z)
        .add(L::splat(ASINH_C3))
        .mul(z)
        .add(L::splat(ASINH_C4))
        .mul(z)
        .add(L::splat(ASINH_C5))
        .mul(z)
        .add(L::splat(ASINH_C6))
        .mul(z)
        .add(L::splat(ASINH_C7))
        .mul(z)
        .add(L::splat(ASINH_C8))
        .mul(z)
        .add(L::splat(ASINH_C9));

    abs_x.add(abs_x.mul(z).mul(acc))
}

/// `acosh(1+z) = sqrt(2z) * (1 + z P(z))` for `1 <= x < 1.4`.
///
/// The rounded square root is short by up to half an ulp. An FMA residual
/// puts that error back before the correction multiply; `x = 1` is zero.
#[inline(always)]
fn acosh_poly<L: Lanes>(x: L) -> L {
    let z = x.sub(L::splat(1.0));
    let acc = L::splat(ACOSH_C0)
        .mul(z)
        .add(L::splat(ACOSH_C1))
        .mul(z)
        .add(L::splat(ACOSH_C2))
        .mul(z)
        .add(L::splat(ACOSH_C3))
        .mul(z)
        .add(L::splat(ACOSH_C4))
        .mul(z)
        .add(L::splat(ACOSH_C5))
        .mul(z)
        .add(L::splat(ACOSH_C6))
        .mul(z)
        .add(L::splat(ACOSH_C7));

    let two_z = z.mul(L::splat(2.0));
    let root = two_z.sqrt();
    let one_p = z.mul(acc).add(L::splat(1.0));
    let extra = root.neg().fma(root, two_z).div(root.add(root)).mul(one_p);
    let y = root.mul(one_p).add(extra);

    L::select(x.cmpeq(L::splat(1.0)), L::splat(0.0), y)
}

/// `atanh(x) = x + x^3 P(x^2)` for `|x| < 1/2`.
#[inline(always)]
fn atanh_poly<L: Lanes>(abs_x: L) -> L {
    let z = abs_x.mul(abs_x);
    let acc = L::splat(ATANH_C0)
        .mul(z)
        .add(L::splat(ATANH_C1))
        .mul(z)
        .add(L::splat(ATANH_C2))
        .mul(z)
        .add(L::splat(ATANH_C3))
        .mul(z)
        .add(L::splat(ATANH_C4))
        .mul(z)
        .add(L::splat(ATANH_C5));

    abs_x.add(abs_x.mul(z).mul(acc))
}

// Keep unoptimized unrolled drivers from duplicating this large frame per vector.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn sinh_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let a = x.abs();
    let z = a.mul(a);

    let series = z.mul(L::splat(f32::from_bits(0x3955_9e2f)));
    let series = series.add(L::splat(f32::from_bits(0x3c08_7bbe))).mul(z);
    let series = series.add(L::splat(f32::from_bits(0x3e2a_aacc))).mul(z);
    let near = a.fma(series, a);

    let e = expm1_lanes(a);
    let half = L::splat(0.5);
    let mid = half.mul(e).add(half.mul(e).div(e.add(L::splat(1.0))));
    let far = exp_lanes(a).mul(half);

    let y = L::select(a.cmpge(L::splat(1.0)), mid, near);
    let y = L::select(a.cmpge(L::splat(16.0)), far, y);
    let y = L::select(a.cmpge(L::splat(EXP_OVERFLOW)), half_exp(a), y);
    let y = flip_sign(y, x);

    L::select(nan, x, y)
}

#[inline(always)]
pub(crate) fn cosh_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let a = x.abs();

    let e = expm1_lanes(a).add(L::splat(1.0));
    let y = e.add(L::splat(1.0).div(e)).mul(L::splat(0.5));
    let y = L::select(a.cmpge(L::splat(EXP_OVERFLOW)), half_exp(a), y);

    L::select(nan, x.add(x), y)
}

#[inline(always)]
pub(crate) fn tanh_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let a = x.abs();
    let z = a.mul(a);

    let mut series = L::splat(f32::from_bits(0xbc11_371b));
    series = series.fma(z, L::splat(f32::from_bits(0x3cb3_27a4)));
    series = series.fma(z, L::splat(f32::from_bits(0xbd5d_0dd1)));
    series = series.fma(z, L::splat(f32::from_bits(0x3e08_8889)));
    series = series.fma(z, L::splat(f32::from_bits(0xbeaa_aaab)));
    let poly = a.fma(z.mul(series), a);

    let e = expm1_lanes(a.mul(L::splat(2.0)));
    let mut y = e.div(e.add(L::splat(2.0)));

    y = L::select(a.cmplt(L::splat(0.3)), poly, y);
    y = L::select(a.cmpge(L::splat(9.0)), L::splat(1.0), y);
    let y = flip_sign(y, x);

    L::select(nan, x, y)
}

/// `seed * sech²(x)`, formed in f64 and rounded once. `1 - y²` of the rounded
/// `tanh` output cancels past 2 ULP once `|tanh|` is near 1 (`team4_grad`
/// reached 20 ULP), an f32 `exp` quotient was still 3 ULP after the seed, and
/// an f32 slope that is subnormal (`x` in `[40, 52]`) or flushed loses the
/// seed product.
#[inline(always)]
pub(crate) fn tanh_seeded_lanes<L: Lanes>(seed: L, x: L) -> L {
    map_pair(seed, x, |factor, sample| factor * sech2_f64(sample))
}

/// `seed * cosh(x)`. An infinite f32 `cosh` of a finite input is rebuilt in f64.
#[inline(always)]
pub(crate) fn cosh_seeded_lanes<L: Lanes>(seed: L, x: L) -> L {
    let slope = cosh_lanes(x);
    let overflow = slope.abs().cmpeq(L::splat(f32::INFINITY));
    hyperbolic_seeded(seed, x, slope, is_finite(x).and(overflow), cosh_f64)
}

/// `seed * sinh(x)`. An infinite f32 `sinh` of a finite input is rebuilt in f64.
#[inline(always)]
pub(crate) fn sinh_seeded_lanes<L: Lanes>(seed: L, x: L) -> L {
    let slope = sinh_lanes(x);
    let overflow = slope.abs().cmpeq(L::splat(f32::INFINITY));
    hyperbolic_seeded(seed, x, slope, is_finite(x).and(overflow), sinh_f64)
}

#[inline(always)]
fn hyperbolic_seeded<L: Lanes>(
    seed: L,
    x: L,
    slope: L,
    repair: L::Mask,
    each: fn(f64) -> f64,
) -> L {
    let direct = seed.mul(slope);

    if !repair.any() {
        return direct;
    }

    L::select(repair, hyperbolic_wide(seed, x, each), direct)
}

#[inline(never)]
fn hyperbolic_wide<L: Lanes>(seed: L, x: L, each: fn(f64) -> f64) -> L {
    map_pair(seed, x, |factor, sample| factor * each(sample))
}

fn cosh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }

    let magnitude = x.abs();
    let rising = exp_f64_extended(magnitude);
    let falling = exp_f64_extended(-magnitude);
    0.5 * (rising + falling)
}

fn sinh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }

    let magnitude = x.abs();
    let rising = exp_f64_extended(magnitude);
    let falling = exp_f64_extended(-magnitude);
    (0.5 * (rising - falling)).copysign(x)
}

fn sech2_f64(x: f64) -> f64 {
    let decay = exp_neg_f64(2.0 * x.abs());
    let slope = 4.0 * decay / ((1.0 + decay) * (1.0 + decay));

    if x.is_finite() {
        slope
    } else if x.is_nan() {
        x
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn asinh_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let a = x.abs();

    let s = a.mul(a).add(L::splat(1.0)).sqrt();
    let near = log1p_lanes(a.add(a.mul(a).div(L::splat(1.0).add(s))));
    let far = log_lanes(a).add(L::splat(LN2_HI)).add(L::splat(LN2_LO));

    let y = L::select(a.cmpge(L::splat(LARGE)), far, near);
    let y = L::select(a.cmplt(L::splat(ASINH_POLY_LIMIT)), asinh_poly(a), y);
    let y = flip_sign(y, x);

    L::select(nan, x, y)
}

#[inline(always)]
pub(crate) fn acosh_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let inf = x.cmpeq(L::splat(f32::INFINITY));

    let xm1 = x.sub(L::splat(1.0));
    let near = log1p_lanes(xm1.add(xm1.mul(x.add(L::splat(1.0))).sqrt()));
    let far = log_lanes(x).add(L::splat(LN2_HI)).add(L::splat(LN2_LO));

    let mut y = L::select(x.cmpge(L::splat(LARGE)), far, near);
    y = L::select(x.cmplt(L::splat(ACOSH_POLY_LIMIT)), acosh_poly(x), y);
    y = L::select(inf, x, y);

    // x < 1 is NaN (the domain error of ATen's `acosh`); a NaN input keeps its payload.
    let y = L::select(x.cmplt(L::splat(1.0)), L::splat(f32::NAN), y);

    L::select(nan, x.sub(x), y)
}

#[inline(always)]
pub(crate) fn atanh_lanes<L: Lanes>(x: L) -> L {
    let nan = x.cmpne(x);
    let a = x.abs();

    let y = log1p_lanes(a.mul(L::splat(2.0)).div(L::splat(1.0).sub(a))).mul(L::splat(0.5));
    let y = L::select(a.cmplt(L::splat(ATANH_POLY_LIMIT)), atanh_poly(a), y);
    let y = flip_sign(y, x);

    // The poles are `+-inf` and |x| > 1 is NaN, as in ATen's `atanh`; a NaN input keeps its payload.
    let y = L::select(
        a.cmpeq(L::splat(1.0)),
        flip_sign(L::splat(f32::INFINITY), x),
        y,
    );
    let y = L::select(a.cmpgt(L::splat(1.0)), L::splat(f32::NAN), y);

    L::select(nan, x.sub(x), y)
}

#[cfg(test)]
mod tests;
