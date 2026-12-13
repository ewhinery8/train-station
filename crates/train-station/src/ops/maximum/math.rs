//! Shared F64 extrema: ties keep the left bits; unordered comparisons pass both seeds.

use crate::ops::shared::lanes::WideLanes;

#[inline(always)]
pub(in crate::ops) fn extremum_f64<W: WideLanes, const MAXIMUM: bool>(left: W, right: W) -> W {
    let right_wins = if MAXIMUM {
        right.cmpgt(left)
    } else {
        right.cmplt(left)
    };
    let chosen = W::select(right_wins, right, left);
    let chosen = W::select(left.cmpeq(left), chosen, W::splat(f64::NAN));
    W::select(right.cmpeq(right), chosen, W::splat(f64::NAN))
}

#[inline(always)]
pub(in crate::ops) fn extremum_slot_f64<W: WideLanes, const MAXIMUM: bool, const LEFT: bool>(
    seed: W,
    left: W,
    right: W,
) -> W {
    let blocked = if MAXIMUM == LEFT {
        left.cmplt(right)
    } else {
        left.cmpgt(right)
    };
    let active = W::select(blocked, W::splat(0.0), seed);
    W::select(left.cmpeq(right), seed.div(W::splat(2.0)), active)
}
