//! The F64 `rsqrt` and `reciprocal` derivatives on F64 registers: plain IEEE operations in a fixed
//! order (no FMA, no host libm), so scalar, SSE2, AVX2 and AVX-512 return the same bits.
//!
//! Each keeps the accurate two-division form in the normal range (within 2 ULP of the exact
//! derivative) and switches, lane by lane, to ATen's `(-0.5 g) * r^3` and `(-g) * r^2` with
//! `r = 1 / sqrt(x)` or `1 / x` where that power is infinite, zero or denormal: there ATen's
//! overflow and flush decide the class (a zero seed against an infinite power is NaN) and the sign
//! of a zero. The same rule as the F32 bodies, with the F64 limits.

use crate::ops::shared::lanes::WideLanes;

/// `1 / sqrt(x)`: two correctly rounded operations, as ATen's `1 / sqrt`.
#[inline(always)]
pub(crate) fn rsqrt_f64<W: WideLanes>(x: W) -> W {
    W::splat(1.0).div(x.sqrt())
}

/// `1 / x`.
#[inline(always)]
pub(crate) fn reciprocal_f64<W: WideLanes>(x: W) -> W {
    W::splat(1.0).div(x)
}

/// `-g / (2 x sqrt(x))`.
#[inline(always)]
pub(crate) fn rsqrt_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    let scaled = W::splat(-0.5).mul(gy);
    let root = x.sqrt();
    let accurate = scaled.div(x.abs()).div(root);
    let unit = W::splat(1.0).div(root);
    let cube = unit.mul(unit).mul(unit);
    let magnitude = cube.abs();
    let tiny = W::select(
        magnitude.cmplt(W::splat(f64::MIN_POSITIVE)),
        scaled.mul(cube),
        accurate,
    );
    W::select(magnitude.cmpgt(W::splat(f64::MAX)), scaled.mul(cube), tiny)
}

/// `-g / x^2`.
#[inline(always)]
pub(crate) fn reciprocal_vjp_f64<W: WideLanes>(gy: W, x: W) -> W {
    let accurate = gy.div(x).div(x).neg();
    let unit = W::splat(1.0).div(x);
    let square = unit.mul(unit);
    let aten = gy.neg().mul(square);
    let low = W::select(square.cmplt(W::splat(f64::MIN_POSITIVE)), aten, accurate);
    W::select(square.cmpgt(W::splat(f64::MAX)), aten, low)
}
