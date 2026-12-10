//! The half-format rounding steps of the autograd compositions of `asin`, `acos`, `atan`, `asinh`,
//! `acosh` and `atanh`: ATen differentiates them as ordinary half tensor operations
//! (`grad * (-x * x + 1).rsqrt()`, `grad / (x * x + 1)`, ...), so every intermediate is rounded to
//! the half format before the next operation reads it.

use crate::dtype::Half;
use crate::ops::shared::lane_ops::round_lanes;
use crate::ops::shared::lanes::Lanes;

/// `x * x` rounded to the half format (`x.pow(2)`, and the product of `-x * x`).
#[inline(always)]
pub(crate) fn rounded_square<H: Half, L: Lanes>(x: L) -> L {
    round_lanes::<H, L>(x.mul(x))
}

/// `value + offset` rounded to the half format.
#[inline(always)]
pub(crate) fn rounded_sum<H: Half, L: Lanes>(value: L, offset: f32) -> L {
    round_lanes::<H, L>(value.add(L::splat(offset)))
}

/// `1 / sqrt(value)` rounded to the half format (`rsqrt` on a half tensor).
#[inline(always)]
pub(crate) fn rounded_rsqrt<H: Half, L: Lanes>(value: L) -> L {
    round_lanes::<H, L>(L::splat(1.0).div(value.sqrt()))
}
