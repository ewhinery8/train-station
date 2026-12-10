//! NaN-propagating `maximum` / `minimum` lane bodies and their cotangent slots.
//!
//! An IEEE tie, including ±0, keeps the left operand's bits. That matches the
//! linked LibTorch 2.14 `at::maximum`/`at::minimum` on this host. Hardware
//! `maxps`/`minps` are not used: they return the second operand on equality.

#![allow(clippy::too_many_arguments)]

use crate::ops::shared::lanes::{LaneMask, Lanes};

const QUIET_NAN: f32 = f32::from_bits(0x7fc0_0000);

#[inline(always)]
pub(crate) fn maximum_lanes<L: Lanes>(left: L, right: L) -> L {
    let nan = left.cmpne(left).or(right.cmpne(right));
    let chosen = L::select(right.cmpgt(left), right, left);
    L::select(nan, L::splat(QUIET_NAN), chosen)
}

#[inline(always)]
pub(crate) fn minimum_lanes<L: Lanes>(left: L, right: L) -> L {
    let nan = left.cmpne(left).or(right.cmpne(right));
    let chosen = L::select(right.cmplt(left), right, left);
    L::select(nan, L::splat(QUIET_NAN), chosen)
}

/// One cotangent slot. The inactive arm is exact `+0`, including a nonfinite seed.
#[inline(always)]
pub(crate) fn extremum_slot<L: Lanes>(
    seed: L,
    left: L,
    right: L,
    maximum: bool,
    left_slot: bool,
) -> L {
    let tie = left.cmpeq(right);
    let left_wins = if maximum {
        left.cmpgt(right)
    } else {
        left.cmplt(right)
    };
    let right_wins = if maximum {
        left.cmplt(right)
    } else {
        left.cmpgt(right)
    };

    let blocked = if left_slot { right_wins } else { left_wins };
    let half = seed.div(L::splat(2.0));

    L::select(tie, half, L::select(blocked, L::splat(0.0), seed))
}
