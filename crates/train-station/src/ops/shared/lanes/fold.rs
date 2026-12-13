//! The canonical sum tree's steps inside one register, for every lane width.
//!
//! [`fold_lanes`](crate::ops::shared::canonical::fold_lanes) pairs lane `i` with lane
//! `i + width` for `width = W / 2` down to `1`. With the tree's `W` lanes held in
//! `W / WIDTH` registers, the widths at or above `WIDTH` are register adds and the widths
//! below it are [`FoldLanes::fold`]. Every step is the same IEEE add on the same operands in
//! the same order, so each lane width gives the scalar tree's bits.

use crate::ops::shared::canonical::{BLOCK, BLOCK_F64, CanonicalFloat, LANES, LANES_F64};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::{F32x1, F64x1, Lanes, WideLanes, WideUnary};

/// An element type with a canonical sum tree: `LANES` lanes and blocks of `BLOCK` elements.
pub(crate) trait TreeElement: LaneElement + CanonicalFloat {
    /// Lanes in one leaf (`256 / size_of::<Self>()`).
    const LANES: usize;
    /// Elements in one leaf block (`16 * LANES`).
    const BLOCK: usize;
    /// `-0.0`: the addend that changes no value, not even the sign of a zero.
    const IDLE: Self;

    /// The mean rule on one total: the divide happens in `f64` and rounds to `Self` once.
    fn mean(self, count: f64) -> Self;

    /// `count` as an element when one divide by it in `Self` has the mean rule's bits. For
    /// F32 that is every count the type holds exactly (`<= 2^24`): the quotient of two F32
    /// values is never within an F64 rounding error of an F32 rounding boundary, so rounding
    /// it once or twice gives the same value.
    fn divisor(count: usize) -> Option<Self>;
}

impl TreeElement for f32 {
    const LANES: usize = LANES;
    const BLOCK: usize = BLOCK;
    const IDLE: Self = -0.0;

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        (f64::from(self) / count) as f32
    }

    #[inline(always)]
    fn divisor(count: usize) -> Option<Self> {
        (count <= 1 << 24).then_some(count as f32)
    }
}

impl TreeElement for f64 {
    const LANES: usize = LANES_F64;
    const BLOCK: usize = BLOCK_F64;
    const IDLE: Self = -0.0;

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        self / count
    }

    #[inline(always)]
    fn divisor(count: usize) -> Option<Self> {
        Some(count as f64)
    }
}

/// A register that can finish the canonical tree. Methods are `#[inline(always)]` so they
/// compile inside the caller's `#[target_feature]` region.
pub(crate) trait FoldLanes: LaneOps {
    /// `lane[i] += lane[i + width]` for `width = WIDTH / 2` down to `1`; returns lane zero.
    fn fold(self) -> Self::Elem;

    /// [`TreeElement::mean`] on every lane.
    fn mean(self, count: f64) -> Self;
}

/// `f32(f64(total) / count)` on the f64 halves of an F32 register.
#[derive(Clone, Copy)]
pub(in crate::ops::shared) struct DivideBy(pub(in crate::ops::shared) f64);

impl WideUnary for DivideBy {
    #[inline(always)]
    fn apply<W: WideLanes>(self, value: W) -> W {
        value.div(W::splat(self.0))
    }
}

impl FoldLanes for F32x1 {
    #[inline(always)]
    fn fold(self) -> f32 {
        f32::from_bits(Lanes::to_bits(self))
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        Lanes::map_wide(self, DivideBy(count))
    }
}

impl FoldLanes for F64x1 {
    #[inline(always)]
    fn fold(self) -> f64 {
        self.0
    }

    #[inline(always)]
    fn mean(self, count: f64) -> Self {
        Self(self.0 / count)
    }
}

/// Folds `R = LANES / WIDTH` registers that hold the tree's lanes in index order: the widths
/// at or above one register, then [`FoldLanes::fold`].
#[inline(always)]
pub(crate) fn fold_registers<L: FoldLanes, const R: usize>(mut lanes: [L; R]) -> L::Elem {
    let mut width = R / 2;
    while width >= 1 {
        for i in 0..width {
            lanes[i] = lanes[i].add(lanes[i + width]);
        }
        width /= 2;
    }

    lanes[0].fold()
}
