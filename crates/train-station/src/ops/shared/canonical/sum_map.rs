//! Pointwise maps applied to each broadcast-reduction contribution.

#![allow(clippy::too_many_arguments)]

use crate::layout::Layout;
use crate::tensor::Tensor;

/// How each source element is transformed before the canonical tree.
#[derive(Clone, Copy)]
pub(crate) enum SumMap<'a> {
    /// Plain seed.
    Identity,
    /// `-seed` (signed zero preserved).
    Negate,
    /// `seed * factor[broadcast]`.
    Mul {
        layout: &'a Layout,
        pointer: *const u8,
    },
    /// `seed / divisor[broadcast]` (IEEE; not the public Div domain check).
    Div {
        layout: &'a Layout,
        pointer: *const u8,
    },
    /// `(-seed) * ((left / right) / right)` with IEEE division.
    DivRight {
        left_layout: &'a Layout,
        left: *const u8,
        right_layout: &'a Layout,
        right: *const u8,
    },
}

impl<'a> SumMap<'a> {
    #[inline]
    pub(crate) fn identity() -> Self {
        Self::Identity
    }

    #[inline]
    pub(crate) fn negate() -> Self {
        Self::Negate
    }

    #[inline]
    pub(crate) fn mul(factor: &'a Tensor, pointer: *const u8) -> Self {
        Self::Mul {
            layout: factor.layout(),
            pointer,
        }
    }

    #[inline]
    pub(crate) fn div(divisor: &'a Tensor, pointer: *const u8) -> Self {
        Self::Div {
            layout: divisor.layout(),
            pointer,
        }
    }

    #[inline]
    pub(crate) fn div_right(
        left: &'a Tensor,
        left_pointer: *const u8,
        right: &'a Tensor,
        right_pointer: *const u8,
    ) -> Self {
        Self::DivRight {
            left_layout: left.layout(),
            left: left_pointer,
            right_layout: right.layout(),
            right: right_pointer,
        }
    }

    #[inline]
    pub(crate) const fn is_identity(self) -> bool {
        matches!(self, Self::Identity)
    }
}

#[inline]
pub(in crate::ops::shared) fn read_broadcast(
    pointer: *const u8,
    layout: &Layout,
    coords: &[usize],
    out_rank: usize,
) -> f32 {
    let offset = broadcast_offset(layout, coords, out_rank);
    // SAFETY: broadcast coords are in-range for a live factor lease.
    unsafe { pointer.add(offset).cast::<f32>().read() }
}

#[inline]
pub(in crate::ops::shared) fn broadcast_offset(
    layout: &Layout,
    coords: &[usize],
    out_rank: usize,
) -> usize {
    let shape = layout.shape();
    let rank = shape.len();
    let leading = out_rank.saturating_sub(rank);
    let strides = layout.byte_strides();
    let mut offset = layout.byte_offset();

    for axis in 0..rank {
        let coord = if shape[axis] <= 1 {
            0
        } else {
            coords[leading + axis]
        };
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[axis]));
    }

    offset
}

// SAFETY: factor pointers are joined under the owner's leases.
unsafe impl Send for SumMap<'_> {}
// SAFETY: workers only read factor storage.
unsafe impl Sync for SumMap<'_> {}

pub(in crate::ops::shared) use crate::ops::shared::canonical::sum_body::{
    DIV_LEADING, DIV_PACKED, DivRightBody, FACTOR_DIVIDE, FACTOR_MULTIPLY, FactorBody, FactorPlace,
    LayoutOp, LayoutRight, NegateBody, PlaceGeom, SumMapBody, factor_f32, factor_place,
};
