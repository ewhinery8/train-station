//! Lane-generic `sin`, `cos`, and `tan`. No libm. The polynomial is the
//! STRICT FMA chain on the reduced angle from [`super::reduce`].

#![allow(clippy::too_many_arguments)]

use super::poly::{mul_pair, two_sum};
use super::reduce::reduce_half_pi;
use crate::ops::shared::lanes::{LaneMask, Lanes};

/// `sin(r) / r = 1 + z (S1 + z (S2 + …))` on `|r| ≤ π/4`, Taylor coefficients
/// rounded to f32 and evaluated with one FMA per coefficient.
const SIN_P: [u32; 5] = [
    0xbe2a_aaab, // -1/6
    0x3c08_8889, // 1/120
    0xb950_0d01, // -1/5040
    0x3638_ef1d, // 1/362880
    0xb2d7_322b, // -1/39916800
];

const COS_P: [u32; 6] = [
    0xbf00_0000, // -1/2
    0x3d2a_aaab, // 1/24
    0xbab6_0b61, // -1/720
    0x37d0_0d01, // 1/40320
    0xb493_f27e, // -1/3628800
    0x310f_76c7, // 1/479001600
];

const TINY: f32 = f32::from_bits(0x3980_0000); // 2^-12

#[inline(always)]
pub(crate) fn sin_lanes<L: Lanes>(x: L) -> L {
    let special = nonfinite(x);
    let abs_x = x.abs();
    let tiny = abs_x.cmplt(L::splat(TINY));

    let (quadrant, reduced, residual) = reduce_half_pi(abs_x);
    let y = apply_odd(quadrant, reduced, residual);

    let y = flip_sign(y, x);
    let y = L::select(tiny, x, y);
    L::select(special, x.sub(x), y)
}

#[inline(always)]
pub(crate) fn cos_lanes<L: Lanes>(x: L) -> L {
    let special = nonfinite(x);
    let abs_x = x.abs();
    let tiny = abs_x.cmplt(L::splat(TINY));

    let (quadrant, reduced, residual) = reduce_half_pi(abs_x);
    let y = apply_even(quadrant, reduced, residual);

    let y = L::select(tiny, L::splat(1.0), y);
    L::select(special, x.sub(x), y)
}

#[inline(always)]
pub(crate) fn tan_lanes<L: Lanes>(x: L) -> L {
    let special = nonfinite(x);
    let abs_x = x.abs();
    let tiny = abs_x.cmplt(L::splat(TINY));

    let (quadrant, reduced, residual) = reduce_half_pi(abs_x);
    let odd = quadrant
        .cmpeq(L::splat(1.0))
        .or(quadrant.cmpeq(L::splat(3.0)));

    let angle = (reduced, residual);
    let sine = dd_sin(angle);
    let cosine = dd_cos(angle);
    let negative_cosine = (cosine.0.neg(), cosine.1.neg());
    let quotient = L::select(odd, dd_div(negative_cosine, sine), dd_div(sine, cosine));

    let y = flip_sign(quotient, x);
    let y = L::select(tiny, x, y);
    L::select(special, x.sub(x), y)
}

/// Sine of a double-f32 angle. The Horner value stays a pair so a later
/// reciprocal near a pole still has the bits a single f32 sine would drop.
#[inline(always)]
fn dd_sin<L: Lanes>(angle: (L, L)) -> (L, L) {
    let z = mul_pair(angle, angle);
    let mut acc = (L::splat(f32::from_bits(SIN_P[4])), L::splat(0.0));
    for coefficient in [SIN_P[3], SIN_P[2], SIN_P[1], SIN_P[0]] {
        acc = dd_add(mul_pair(acc, z), L::splat(f32::from_bits(coefficient)));
    }

    mul_pair(angle, dd_add(mul_pair(z, acc), L::splat(1.0)))
}

#[inline(always)]
fn dd_cos<L: Lanes>(angle: (L, L)) -> (L, L) {
    let z = mul_pair(angle, angle);
    let mut acc = (L::splat(f32::from_bits(COS_P[5])), L::splat(0.0));
    for coefficient in [COS_P[4], COS_P[3], COS_P[2], COS_P[1], COS_P[0]] {
        acc = dd_add(mul_pair(acc, z), L::splat(f32::from_bits(coefficient)));
    }

    dd_add(mul_pair(z, acc), L::splat(1.0))
}

#[inline(always)]
fn dd_add<L: Lanes>(left: (L, L), right: L) -> (L, L) {
    let (sum, error) = two_sum(left.0, right);
    two_sum(sum, left.1.add(error))
}

/// One rounded f32 quotient of two double-f32 values.
#[inline(always)]
fn dd_div<L: Lanes>(numer: (L, L), denom: (L, L)) -> L {
    let quotient = numer.0.div(denom.0);
    let (product, product_error) = two_prod_local(quotient, denom.0);
    let (rest, rest_error) = two_sum(numer.0, product.neg());
    let low = rest_error
        .sub(product_error)
        .add(numer.1)
        .sub(quotient.mul(denom.1));
    let (rest, _) = two_sum(rest, low);

    quotient.add(rest.div(denom.0))
}

#[inline(always)]
fn two_prod_local<L: Lanes>(left: L, right: L) -> (L, L) {
    let product = left.mul(right);
    (product, left.fma(right, product.neg()))
}

#[inline(always)]
fn apply_odd<L: Lanes>(quadrant: L, reduced: L, residual: L) -> L {
    let angle = (reduced, residual);
    let sine = round_pair(dd_sin(angle));
    let cosine = round_pair(dd_cos(angle));

    let q0 = quadrant.cmpeq(L::splat(0.0));
    let q1 = quadrant.cmpeq(L::splat(1.0));
    let q2 = quadrant.cmpeq(L::splat(2.0));

    let y = L::select(q0, sine, cosine.neg());
    let y = L::select(q1, cosine, y);
    L::select(q2, sine.neg(), y)
}

#[inline(always)]
fn apply_even<L: Lanes>(quadrant: L, reduced: L, residual: L) -> L {
    let angle = (reduced, residual);
    let sine = round_pair(dd_sin(angle));
    let cosine = round_pair(dd_cos(angle));

    let q0 = quadrant.cmpeq(L::splat(0.0));
    let q1 = quadrant.cmpeq(L::splat(1.0));
    let q2 = quadrant.cmpeq(L::splat(2.0));

    let y = L::select(q0, cosine, sine);
    let y = L::select(q1, sine.neg(), y);
    L::select(q2, cosine.neg(), y)
}

#[inline(always)]
fn round_pair<L: Lanes>(value: (L, L)) -> L {
    value.0.add(value.1)
}

#[inline(always)]
fn nonfinite<L: Lanes>(x: L) -> L::Mask {
    x.cmpne(x).or(x.abs().cmpeq(L::splat(f32::INFINITY)))
}

#[inline(always)]
pub(crate) fn flip_sign<L: Lanes>(value: L, source: L) -> L {
    let negative = source.shr_u32(31).i32_bits_to_f32().cmpeq(L::splat(1.0));
    L::select(negative, value.neg(), value)
}

#[cfg(test)]
mod tests;
