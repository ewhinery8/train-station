//! Argument reduction for `sin` / `cos` / `tan`.
//!
//! Cody–Waite for `|x| < 2^15`. Payne–Hanek (12-bit exact products into a
//! fixed-point window of `2/π`) for every larger finite input. The triple
//! π/2 split is short by ~8e-20; at `|x| ≈ 5.25e4` (`0x474d246f`) that tail
//! is 3 ULP of `cos`, so the switch sits below the exact `n * 201/128` bound.
//! Both paths are `Lanes` arithmetic, so scalar, SSE2, and AVX2 round the same way.

#![allow(clippy::min_ident_chars)]
#![allow(clippy::too_many_arguments)]

use super::poly::{two_prod, two_sum};
use crate::ops::shared::lanes::{LaneMask, Lanes};

const INV_HI: f32 = f32::from_bits(0x3f22_f983);
const INV_LO: f32 = f32::from_bits(0x32dc_9c88);
const INV_TINY: f32 = f32::from_bits(0x25a9_4fe1);
/// `201/128`, so `n * PIO2_HI` is exact for every integer `|n| <= 83443`.
const PIO2_HI: f32 = 1.570_312_5;
const PIO2_LO: f32 = f32::from_bits(0x39fd_aa22);
const PIO2_TINY: f32 = f32::from_bits(0x2c34_611a);
const REDUCTION_LIMIT: f32 = 32_768.0;

/// Top 32-bit limbs of `2/π` after the binary point (MSB limb first).
const LIMB_LO: [f32; 16] = [
    878.0, 1321.0, 2001.0, 3520.0, 1433.0, 65.0, 939.0, 1377.0, 3642.0, 736.0, 3818.0, 540.0,
    2844.0, 1854.0, 1525.0, 1156.0,
];
const LIMB_MID: [f32; 16] = [
    3992.0, 1089.0, 629.0, 845.0, 1577.0, 1081.0, 1302.0, 3004.0, 582.0, 1245.0, 1170.0, 3353.0,
    478.0, 666.0, 2083.0, 2996.0,
];
const LIMB_HI: [f32; 16] = [
    162.0, 78.0, 252.0, 245.0, 219.0, 60.0, 254.0, 222.0, 183.0, 66.0, 6.0, 9.0, 254.0, 177.0,
    232.0, 46.0,
];

/// Quadrant `q` in `0..4` and reduced angle `hi + lo` in `[-π/4, π/4]` for `|x|`.
#[inline(always)]
pub(crate) fn reduce_half_pi<L: Lanes>(abs_x: L) -> (L, L, L) {
    let large = abs_x.cmpge(L::splat(REDUCTION_LIMIT));
    let (quadrant, reduced, residual) = cody_waite(abs_x);

    if !large.any() {
        return (quadrant, reduced, residual);
    }

    let (quadrant_large, reduced_large, residual_large) = payne_hanek(abs_x);

    (
        L::select(large, quadrant_large, quadrant),
        L::select(large, reduced_large, reduced),
        L::select(large, residual_large, residual),
    )
}

#[inline(always)]
fn cody_waite<L: Lanes>(x: L) -> (L, L, L) {
    let (hi, lo) = two_prod(x, L::splat(INV_HI));
    let lo = x.fma(L::splat(INV_LO), lo);
    let lo = x.fma(L::splat(INV_TINY), lo);
    let (y_hi, y_lo) = two_sum(hi, lo);
    let n = y_hi.add(y_lo).round();

    let (p_hi, p_lo) = two_prod(n, L::splat(PIO2_HI));
    let (q_hi, q_lo) = two_prod(n, L::splat(PIO2_LO));

    let (r, e1) = two_sum(x, p_hi.neg());
    let (r, e2) = two_sum(r, p_lo.neg());
    let (r, e3) = two_sum(r, q_hi.neg());
    let (r, e4) = two_sum(r, q_lo.neg());
    let (r, e5) = two_sum(r, n.mul(L::splat(-PIO2_TINY)));

    let (angle, residual) = add_f32(r, L::splat(0.0), e1);
    let (angle, residual) = add_f32(angle, residual, e2);
    let (angle, residual) = add_f32(angle, residual, e3);
    let (angle, residual) = add_f32(angle, residual, e4);
    let (angle, residual) = add_f32(angle, residual, e5);

    (rem4(n), angle, residual)
}

/// Add an f32 term into a normalized pair. Matches a Dekker step: the new
/// low word is `lo +` the exact residual of `hi + term`.
#[inline(always)]
fn add_f32<L: Lanes>(hi: L, lo: L, term: L) -> (L, L) {
    let (sum, error) = two_sum(hi, term);
    two_sum(sum, lo.add(error))
}

#[inline(always)]
fn add_pair<L: Lanes>(left: (L, L), right: (L, L)) -> (L, L) {
    let (sum, error) = two_sum(left.0, right.0);
    two_sum(sum, left.1.add(right.1).add(error))
}

#[inline(always)]
fn rem4<L: Lanes>(n: L) -> L {
    let q = n.sub(n.mul(L::splat(0.25)).trunc().mul(L::splat(4.0)));
    L::select(q.cmplt(L::splat(0.0)), q.add(L::splat(4.0)), q)
}

#[cold]
#[inline(never)]
fn payne_hanek<L: Lanes>(abs_x: L) -> (L, L, L) {
    let exponent = abs_x
        .and_u32(0x7f80_0000)
        .shr_u32(23)
        .i32_bits_to_f32()
        .sub(L::splat(127.0));
    let mantissa = abs_x
        .and_u32(0x007f_ffff)
        .or_u32(0x0080_0000)
        .i32_bits_to_f32();
    let m0 = mantissa
        .trunc_to_i32_bits()
        .and_u32(0xFFF)
        .i32_bits_to_f32();
    let m1 = mantissa.trunc_to_i32_bits().shr_u32(12).i32_bits_to_f32();

    let mut bins = [L::splat(0.0); 10];
    for index in 0..16 {
        let shift0 = exponent
            .sub(L::splat((32 * index) as f32))
            .add(L::splat(15.0));

        let lo = L::splat(LIMB_LO[index]);
        let mid = L::splat(LIMB_MID[index]);
        let hi = L::splat(LIMB_HI[index]);

        add_product(&mut bins, m0, lo, shift0);
        add_product(&mut bins, m0, mid, shift0.add(L::splat(12.0)));
        add_product(&mut bins, m0, hi, shift0.add(L::splat(24.0)));
        add_product(&mut bins, m1, lo, shift0.add(L::splat(12.0)));
        add_product(&mut bins, m1, mid, shift0.add(L::splat(24.0)));
        add_product(&mut bins, m1, hi, shift0.add(L::splat(36.0)));
    }

    carry_bins(&mut bins);
    quadrant_and_angle(&bins)
}

#[inline(always)]
fn add_product<L: Lanes>(bins: &mut [L; 10], left: L, right: L, shift: L) {
    let product = left.mul(right);

    // The high half sits 12 bits above `shift`, so a product still feeds the
    // 96-bit window when `shift` is as low as -23.
    let reaches = shift
        .cmpgt(L::splat(-24.0))
        .and(shift.cmplt(L::splat(96.0)));

    if !reaches.any() {
        return;
    }

    let low = product.trunc_to_i32_bits().and_u32(0xFFF).i32_bits_to_f32();
    let high = product.trunc_to_i32_bits().shr_u32(12).i32_bits_to_f32();
    add_piece(bins, low, shift);
    add_piece(bins, high, shift.add(L::splat(12.0)));
}

#[inline(always)]
fn add_piece<L: Lanes>(bins: &mut [L; 10], piece: L, shift: L) {
    let gate = shift
        .cmpgt(L::splat(-12.0))
        .and(shift.cmplt(L::splat(96.0)));

    if !gate.any() {
        return;
    }

    // A negative shift keeps the bits that land at position 0 and drops the rest.
    let mut entered = piece;
    for bit in 1..12 {
        let dropped = piece.trunc_to_i32_bits().shr_u32(bit).i32_bits_to_f32();
        entered = L::select(shift.cmpeq(L::splat(-(bit as f32))), dropped, entered);
    }

    let below = shift.cmplt(L::splat(0.0));
    let piece = L::select(below, entered, piece);
    let shift = L::select(below, L::splat(0.0), shift);

    let bin = shift.mul(L::splat(1.0 / 12.0)).trunc();
    let offset = shift.sub(bin.mul(L::splat(12.0)));

    let mut power = L::splat(1.0);
    let mut step = 1.0f32;
    for bit in 0..12 {
        power = L::select(offset.cmpeq(L::splat(bit as f32)), L::splat(step), power);
        step *= 2.0;
    }

    let placed = piece.mul(power);
    let bits = placed.trunc_to_i32_bits();
    let stay = bits.and_u32(0xFFF).i32_bits_to_f32();
    let carry = bits.shr_u32(12).i32_bits_to_f32();

    for index in 0..9 {
        let here = gate.and(bin.cmpeq(L::splat(index as f32)));
        bins[index] = L::select(here, bins[index].add(stay), bins[index]);
        bins[index + 1] = L::select(here, bins[index + 1].add(carry), bins[index + 1]);
    }
}

#[inline(always)]
fn carry_bins<L: Lanes>(bins: &mut [L; 10]) {
    for index in 0..9 {
        let bits = bins[index].trunc_to_i32_bits();
        bins[index] = bits.and_u32(0xFFF).i32_bits_to_f32();
        let carry = bits.shr_u32(12).i32_bits_to_f32();
        bins[index + 1] = bins[index + 1].add(carry);
    }
    bins[9] = bins[9].trunc_to_i32_bits().and_u32(0xFFF).i32_bits_to_f32();
}

#[inline(always)]
fn quadrant_and_angle<L: Lanes>(bins: &[L; 10]) -> (L, L, L) {
    let bin5 = bins[5].trunc_to_i32_bits();
    let frac10 = bin5.and_u32(0x3FF).i32_bits_to_f32();
    let quadrant = bin5.shr_u32(10).and_u32(0x3).i32_bits_to_f32();
    let half = frac10.cmpge(L::splat(512.0));

    let terms = [
        (bins[0], -70),
        (bins[1], -58),
        (bins[2], -46),
        (bins[3], -34),
        (bins[4], -22),
        (frac10, -10),
    ];
    let mut hi = L::splat(0.0);
    let mut lo = L::splat(0.0);
    for (piece, power) in terms {
        (hi, lo) = add_f32(hi, lo, piece.mul(L::splat(pow2(power))));
    }

    let (folded_sub, fold_error) = two_sum(hi, L::splat(-1.0));
    let folded = L::select(half, folded_sub, hi);
    let lo = L::select(half, lo.add(fold_error), lo);
    let quadrant = L::select(half, rem4(quadrant.add(L::splat(1.0))), quadrant);

    let mut angle = two_prod(folded, L::splat(PIO2_HI));
    angle = add_pair(angle, two_prod(folded, L::splat(PIO2_LO)));
    angle = add_f32(angle.0, angle.1, folded.mul(L::splat(PIO2_TINY)));
    angle = add_pair(angle, two_prod(lo, L::splat(PIO2_HI)));
    angle = add_f32(angle.0, angle.1, lo.mul(L::splat(PIO2_LO)));

    (quadrant, angle.0, angle.1)
}

#[inline(always)]
fn pow2(power: i32) -> f32 {
    f32::from_bits(((power + 127) as u32) << 23)
}
