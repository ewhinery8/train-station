//! Float exponent-bit helpers for transcendentals.

use crate::ops::shared::lanes::{LaneMask, Lanes};

/// Build the bit pattern `(trunc(n) as i32) << 23` in each lane.
#[inline(always)]
pub(crate) fn exponent_delta_bits<L: Lanes>(n: L) -> L {
    n.trunc_to_i32_bits().shl_u32(23)
}

/// `2^n` as a normal f32 for integer `n` in `[-126, 127]`.
#[inline(always)]
fn pow2_factor<L: Lanes>(n: L) -> L {
    n.trunc_to_i32_bits()
        .add_i32_bits(L::splat(f32::from_bits(127)))
        .shl_u32(23)
}

/// `x * 2^n` by two normal factors when every lane has integer `n` in
/// `[-126, 126]`. One branch covers the rest with [`scale_pow2`].
#[inline(always)]
pub(crate) fn scale_pow2_fast<L: Lanes>(x: L, n: L) -> L {
    let outside = n.cmplt(L::splat(-126.0)).or(n.cmpgt(L::splat(126.0)));

    if outside.any() {
        return scale_pow2(x, n);
    }

    let high = n.mul(L::splat(0.5)).trunc();
    let low = n.sub(high);
    x.mul(pow2_factor(high)).mul(pow2_factor(low))
}

/// `x * 2^n` with IEEE gradual underflow.
///
/// Large negative `n` is applied as `(x · 2^(n+k)) · 2^(-k)` so the exponent
/// field never wraps; the second multiply produces subnormals / zero correctly.
#[inline(always)]
pub(crate) fn scale_pow2<L: Lanes>(x: L, n: L) -> L {
    // Spill before `biased(x)+n` can reach 0 for normal `x` (bias 1..254).
    const SPILL: f32 = 64.0;
    // 2^-64: biased exponent 63.
    const TWO_NEG_SPILL: f32 = f32::from_bits(0x1f80_0000);
    // 2^+64: biased exponent 191.
    const TWO_POS_SPILL: f32 = f32::from_bits(0x5f80_0000);

    let overflow = n.cmpgt(L::splat(200.0));
    let underflow = n.cmplt(L::splat(-200.0));
    let neg_spill = n.cmplt(L::splat(-SPILL));
    let pos_spill = n.cmpgt(L::splat(SPILL));

    let n_adj = L::select(neg_spill, n.add(L::splat(SPILL)), n);
    let n_adj = L::select(pos_spill, n_adj.sub(L::splat(SPILL)), n_adj);
    let y = x.add_i32_bits(exponent_delta_bits(n_adj));
    let y = L::select(neg_spill, y.mul(L::splat(TWO_NEG_SPILL)), y);
    let y = L::select(pos_spill, y.mul(L::splat(TWO_POS_SPILL)), y);

    let signed_inf = L::select(
        x.cmplt(L::splat(0.0)),
        L::splat(f32::NEG_INFINITY),
        L::splat(f32::INFINITY),
    );

    let y = L::select(underflow, x.mul(L::splat(0.0)), y);
    L::select(overflow, signed_inf, y)
}

/// Error-free sum `(sum, error)` with `sum + error = a + b` when no overflow.
#[inline(always)]
pub(crate) fn two_sum<L: Lanes>(left: L, right: L) -> (L, L) {
    let sum = left.add(right);
    let right_virtual = sum.sub(left);
    let left_virtual = sum.sub(right_virtual);
    let right_roundoff = right.sub(right_virtual);
    let left_roundoff = left.sub(left_virtual);
    (sum, left_roundoff.add(right_roundoff))
}

/// Exact two-product via FMA: `product + error = left * right` when finite.
#[inline(always)]
pub(crate) fn two_prod<L: Lanes>(left: L, right: L) -> (L, L) {
    let product = left.mul(right);
    let error = left.fma(right, product.neg());
    (product, error)
}

/// Double-F32 product. Drops the `lo * lo` term (below a 48-bit pair).
#[inline(always)]
pub(crate) fn mul_pair<L: Lanes>(left: (L, L), right: (L, L)) -> (L, L) {
    let (left_hi, left_lo) = left;
    let (right_hi, right_lo) = right;
    let (product, error) = two_prod(left_hi, right_hi);
    let cross = left_hi.mul(right_lo).add(left_lo.mul(right_hi));
    two_sum(product, error.add(cross))
}

/// Exact two-product `factor * (hi + lo)`. Nonfinite high products keep the f32 product.
#[inline(always)]
pub(crate) fn mul_f32_pair<L: Lanes>(factor: L, hi: L, lo: L) -> (L, L) {
    let (hi_product, hi_error) = two_prod(factor, hi);
    let (lo_product, lo_error) = two_prod(factor, lo);

    let finite = hi_product
        .cmpeq(hi_product)
        .and(hi_product.abs().cmpne(L::splat(f32::INFINITY)));

    let (sum, sum_error) = two_sum(hi_product, lo_product);
    let (wide_hi, wide_lo) = two_sum(sum, hi_error.add(lo_error).add(sum_error));

    (
        L::select(finite, wide_hi, hi_product),
        L::select(finite, wide_lo, L::splat(0.0)),
    )
}
