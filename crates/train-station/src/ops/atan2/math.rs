//! F64 quadrant reconstruction around the existing inverse-tangent core.

use crate::ops::shared::lanes::WideLanes;
use crate::ops::shared::math::inverse_f64::atan_f64;
use crate::ops::shared::math::trig_f64::with_sign_of;

#[inline(always)]
pub(super) fn atan2_f64<W: WideLanes>(y: W, x: W) -> W {
    let zero = W::splat(0.0);
    let pi = W::splat(std::f64::consts::PI);
    let half = W::splat(std::f64::consts::FRAC_PI_2);
    let quarter = W::splat(std::f64::consts::FRAC_PI_4);
    let sign = W::splat(-0.0);

    let negative_x = W::splat(1.0).add_bits(x.and_bits(sign)).cmplt(zero);
    let angle = atan_f64(y.abs().div(x.abs()));
    // The low part of pi keeps the subtraction accurate beside the negative x axis.
    let reflected = pi.sub(angle.sub(W::splat(1.224_646_799_147_353_2e-16)));

    let mut result = with_sign_of(W::select(negative_x, reflected, angle), y);
    result = W::select(
        y.abs().cmpeq(W::splat(f64::INFINITY)),
        with_sign_of(half, y),
        result,
    );

    let both_infinite = with_sign_of(
        W::select(negative_x, quarter.mul(W::splat(3.0)), quarter),
        y,
    );
    let infinite_x = W::select(
        y.abs().cmpeq(W::splat(f64::INFINITY)),
        both_infinite,
        with_sign_of(W::select(negative_x, pi, zero), y),
    );
    result = W::select(x.abs().cmpeq(W::splat(f64::INFINITY)), infinite_x, result);
    result = W::select(x.cmpeq(zero), with_sign_of(half, y), result);
    result = W::select(
        y.cmpeq(zero),
        with_sign_of(W::select(negative_x, pi, zero), y),
        result,
    );

    result = W::select(x.cmpeq(x), result, W::splat(f64::NAN));
    W::select(y.cmpeq(y), result, W::splat(f64::NAN))
}

/// The existing VJP form: seed times numerator times masked reciprocal of the square sum.
#[inline(always)]
pub(super) fn seeded<const FOR_Y: bool, L: crate::ops::shared::lane_ops::LaneOps<Elem = f64>>(
    seed: L,
    y: L,
    x: L,
) -> L {
    let numerator = if FOR_Y { x } else { y.neg() };
    seed.mul(numerator).mul(masked_reciprocal(y, x))
}

/// Both partials from one masked reciprocal. Each product matches [`seeded`].
#[inline(always)]
pub(super) fn seeded_both<L: crate::ops::shared::lane_ops::LaneOps<Elem = f64>>(
    seed: L,
    y: L,
    x: L,
) -> (L, L) {
    let slope = masked_reciprocal(y, x);
    (seed.mul(x).mul(slope), seed.mul(y.neg()).mul(slope))
}

#[inline(always)]
fn masked_reciprocal<L: crate::ops::shared::lane_ops::LaneOps<Elem = f64>>(y: L, x: L) -> L {
    let denominator = x.mul(x).add(y.mul(y));
    let zero = L::splat(0.0);

    L::select(
        denominator.cmpeq(zero),
        zero,
        L::splat(1.0).div(denominator),
    )
}
