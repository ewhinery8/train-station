//! `sin`, `cos` and `tan` on F64 registers, and their derivatives: plain IEEE f64 add, sub, mul,
//! div, compare, blend and integer bit operations in a fixed order (no FMA), so scalar, SSE2,
//! AVX2 and AVX-512 return the same bits. A few ULP.
//!
//! `|x|` below [`LIMIT`] (`2^20` quarter turns) is reduced by `n = round(|x| 2/pi)` with `pi/2` as
//! three 33-bit parts whose products with `n` are exact plus a low tail, leaving a double-double
//! angle `(h, l)` with `|h| <= pi/4`; the fdlibm `__kernel_sin` and `__kernel_cos` minimax
//! polynomials give both functions and the quadrant `n mod 4` selects and signs them. `tan` is
//! their quotient (the reciprocal of the other one on odd quadrants). A lane at or past [`LIMIT`]
//! (finite) is repaired outside the vector body by the host function, one lane at a time; a
//! NaN or infinite lane gives `x - x` as the F32 bodies do.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

#![allow(clippy::min_ident_chars)]

use super::wide::{ROUND_MAGIC, horner};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{LaneMask, WideLanes};

/// `2^20 * pi / 2` rounded down: the reduction's parts are exact for `n < 2^20`.
const LIMIT: f64 = 1_647_099.0;
const INV_HALF_PI: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
/// `pi/2` as `P1 + P2 + P3 + P3_TAIL`; each of the first three has 33 significant bits.
const P1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const P2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const P3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
const P3_TAIL: f64 = f64::from_bits(0x397b_839a_2520_49c1);
const SIGN: f64 = f64::from_bits(0x8000_0000_0000_0000);
/// Clears the low word: `|h| / 4` rounded to its high 21 mantissa bits.
const HIGH_WORD: f64 = f64::from_bits(0xffff_ffff_0000_0000);
/// `sin(h) = h + h^3 (S1 + z (S2 + ...))`, fdlibm `S1..S6`, with `z = h^2`.
const SIN_TAIL: [f64; 5] = [
    f64::from_bits(0x3f81_1111_1110_f8a6),
    f64::from_bits(0xbf2a_01a0_19c1_61d5),
    f64::from_bits(0x3ec7_1de3_57b1_fe7d),
    f64::from_bits(0xbe5a_e5e6_8a2b_9ceb),
    f64::from_bits(0x3de5_d93a_5acf_d57c),
];
const SIN_FIRST: f64 = f64::from_bits(0xbfc5_5555_5555_5549);
/// fdlibm `C1..C6`: `cos(h) = 1 - z/2 + z^2 (C1 + z (C2 + ...))`.
const COS_SERIES: [f64; 6] = [
    f64::from_bits(0x3fa5_5555_5555_554c),
    f64::from_bits(0xbf56_c16c_16c1_5177),
    f64::from_bits(0x3efa_01a0_19cb_1590),
    f64::from_bits(0xbe92_7e4f_809c_52ad),
    f64::from_bits(0x3e21_ee9e_bdb4_b1c4),
    f64::from_bits(0xbda8_fae9_be88_38d4),
];

/// `(h, l, m)`: `|x| = n pi/2 + h + l` with `|h| <= pi/4` and `m = n mod 4` as a value in `0..=3`.
// Provenance: OpenLibm 0.8.7 src/e_rem_pio2.c split constants, adapted reduction (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn reduce<W: WideLanes>(magnitude: W) -> (W, W, W) {
    let n = magnitude
        .mul(W::splat(INV_HALF_PI))
        .add(W::splat(ROUND_MAGIC))
        .sub(W::splat(ROUND_MAGIC));

    let first = magnitude.sub(n.mul(W::splat(P1)));
    let (second, low_second) = two_sum(first, n.mul(W::splat(P2)).neg());
    let (third, low_third) = two_sum(second, n.mul(W::splat(P3)).neg());
    let low = low_second.add(low_third).sub(n.mul(W::splat(P3_TAIL)));
    let high = third.add(low);
    let low = low.sub(high.sub(third));

    // `round(n / 4 - 3/8)` is `floor(n / 4)`, so `n - 4 floor(n / 4)` is `n mod 4`.
    let quarter = n
        .mul(W::splat(0.25))
        .sub(W::splat(0.375))
        .add(W::splat(ROUND_MAGIC))
        .sub(W::splat(ROUND_MAGIC));

    (high, low, n.sub(quarter.mul(W::splat(4.0))))
}

/// `(s, e)` with `s = a + b` rounded and `s + e = a + b` exactly.
#[inline(always)]
fn two_sum<W: WideLanes>(a: W, b: W) -> (W, W) {
    let sum = a.add(b);
    let carried = sum.sub(a);
    (sum, a.sub(sum.sub(carried)).add(b.sub(carried)))
}

/// fdlibm `__kernel_sin(h, l)` for `|h| <= pi/4`.
// Provenance: OpenLibm 0.8.7 src/k_sin.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn kernel_sin<W: WideLanes>(h: W, l: W) -> W {
    let z = h.mul(h);
    let v = z.mul(h);
    let r = horner(z, &SIN_TAIL);
    let inner = z.mul(W::splat(0.5).mul(l).sub(v.mul(r))).sub(l);
    h.sub(inner.sub(v.mul(W::splat(SIN_FIRST))))
}

/// fdlibm `__kernel_cos(h, l)` for `|h| <= pi/4`: below 0.3 the direct form, above it with the
/// leading part `|h| / 4` (or 0.28125 past 0.78125) taken out of `1 - z/2` exactly.
// Provenance: OpenLibm 0.8.7 src/k_cos.c (Sun); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn kernel_cos<W: WideLanes>(h: W, l: W) -> W {
    let z = h.mul(h);
    let r = z.mul(horner(z, &COS_SERIES));
    let tail = z.mul(r).sub(h.mul(l));
    let near = W::splat(1.0).sub(W::splat(0.5).mul(z).sub(tail));

    let magnitude = h.abs();
    let leading = W::select(
        magnitude.cmpgt(W::splat(0.78125)),
        W::splat(0.28125),
        magnitude.mul(W::splat(0.25)).and_bits(W::splat(HIGH_WORD)),
    );
    let far = W::splat(1.0)
        .sub(leading)
        .sub(W::splat(0.5).mul(z).sub(leading).sub(tail));

    W::select(magnitude.cmplt(W::splat(0.3)), near, far)
}

/// `value` with the sign of `x` (a zero included): the product with `+-1`.
#[inline(always)]
pub(crate) fn with_sign_of<W: WideLanes>(value: W, x: W) -> W {
    value.mul(W::splat(1.0).add_bits(x.and_bits(W::splat(SIGN))))
}

/// `finite` on a lane below infinity in magnitude, `x - x` (NaN) on an infinite or NaN lane.
#[inline(always)]
fn with_specials<W: WideLanes>(x: W, finite: W) -> W {
    W::select(x.abs().cmplt(W::splat(f64::INFINITY)), finite, x.sub(x))
}

#[inline(always)]
fn sin_core<W: WideLanes>(x: W) -> W {
    let (h, l, m) = reduce(x.abs());
    let upper = m.cmpge(W::splat(2.0));
    let odd = W::select(upper, m.sub(W::splat(2.0)), m).cmpeq(W::splat(1.0));

    let y = W::select(odd, kernel_cos(h, l), kernel_sin(h, l));
    let y = W::select(upper, y.neg(), y);

    with_specials(x, with_sign_of(y, x))
}

#[inline(always)]
fn cos_core<W: WideLanes>(x: W) -> W {
    let (h, l, m) = reduce(x.abs());
    let upper = m.cmpge(W::splat(2.0));
    let odd = W::select(upper, m.sub(W::splat(2.0)), m).cmpeq(W::splat(1.0));

    let y = W::select(odd, kernel_sin(h, l), kernel_cos(h, l));

    // `m (3 - m)` is 2 on quadrants 1 and 2 and 0 on 0 and 3.
    let negative = m.mul(W::splat(3.0).sub(m)).cmpgt(W::splat(1.0));

    with_specials(x, W::select(negative, y.neg(), y))
}

#[inline(always)]
fn tan_core<W: WideLanes>(x: W) -> W {
    let (h, l, m) = reduce(x.abs());
    let upper = m.cmpge(W::splat(2.0));
    let odd = W::select(upper, m.sub(W::splat(2.0)), m).cmpeq(W::splat(1.0));

    let (sine, cosine) = (kernel_sin(h, l), kernel_cos(h, l));
    let quotient = W::select(odd, cosine.neg().div(sine), sine.div(cosine));

    with_specials(x, with_sign_of(quotient, x))
}

/// Replaces every finite lane at or past [`LIMIT`] by `host` of the input; the common case is one
/// compare and a branch.
#[inline(always)]
fn repair<L: LaneOps<Elem = f64> + WideLanes>(x: L, y: L, host: fn(f64) -> f64) -> L {
    let beyond = <L as WideLanes>::cmpge(<L as WideLanes>::abs(x), <L as WideLanes>::splat(LIMIT));
    let flag = <L as WideLanes>::select(
        beyond,
        <L as WideLanes>::splat(1.0),
        <L as WideLanes>::splat(0.0),
    );

    if !<L as LaneOps>::cmpne(flag, <L as LaneOps>::splat(0.0)).any() {
        return y;
    }

    repair_lanes(x, y, host)
}

#[inline(never)]
fn repair_lanes<L: LaneOps<Elem = f64>>(x: L, y: L, host: fn(f64) -> f64) -> L {
    const { assert!(L::WIDTH <= 8) };

    let mut inputs = [0.0f64; 8];
    let mut outputs = [0.0f64; 8];

    // SAFETY: each array holds eight f64 values, at least `WIDTH`.
    unsafe {
        x.store(inputs.as_mut_ptr());
        y.store(outputs.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let magnitude = inputs[lane].abs();
        if (LIMIT..f64::INFINITY).contains(&magnitude) {
            outputs[lane] = host(inputs[lane]);
        }
    }

    // SAFETY: `outputs` holds `WIDTH` initialized values.
    unsafe { L::load(outputs.as_ptr()) }
}

#[inline(always)]
pub(crate) fn sin_f64<L: LaneOps<Elem = f64> + WideLanes>(x: L) -> L {
    repair(x, sin_core(x), f64::sin)
}

#[inline(always)]
pub(crate) fn cos_f64<L: LaneOps<Elem = f64> + WideLanes>(x: L) -> L {
    repair(x, cos_core(x), f64::cos)
}

#[inline(always)]
pub(crate) fn tan_f64<L: LaneOps<Elem = f64> + WideLanes>(x: L) -> L {
    repair(x, tan_core(x), f64::tan)
}

#[inline(always)]
fn product<W: WideLanes>(left: W, right: W) -> W {
    left.mul(right)
}

/// `g cos(x)`.
#[inline(always)]
pub(crate) fn sin_vjp_f64<L: LaneOps<Elem = f64> + WideLanes>(gy: L, x: L) -> L {
    product(gy, cos_f64(x))
}

/// `g (-sin(x))`.
#[inline(always)]
pub(crate) fn cos_vjp_f64<L: LaneOps<Elem = f64> + WideLanes>(gy: L, x: L) -> L {
    product(gy, <L as WideLanes>::neg(sin_f64(x)))
}

/// `g (1 + y^2)` from the saved output `y`.
#[inline(always)]
pub(crate) fn tan_vjp_f64<L: LaneOps<Elem = f64> + WideLanes>(gy: L, output: L) -> L {
    let square = product(output, output);
    product(
        gy,
        <L as WideLanes>::add(<L as WideLanes>::splat(1.0), square),
    )
}

#[cfg(test)]
mod tests;
