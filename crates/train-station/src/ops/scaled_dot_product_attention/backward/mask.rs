//! The float-mask gradient: one scalar score adjoint per query-key pair.
//!
//! A mask element's gradient is the sum of the score adjoints `W = p · (dp - delta)` of
//! every pair it broadcasts to, in the canonical order over the broadcast index: sixty-four
//! lanes within a block, folded by halves, and the blocks on a binary counter. Each pair's
//! score, probability and output-gradient product are the chains the fused passes run, one
//! `mul_add` at a time. A pair that takes no part in its row (it is excluded, or the row has
//! no maximum above `-inf`) adds `+0.0`. The sum is published as `+0.0` for either zero and
//! `f32::NAN` for any NaN.

use super::exact::Pairs;
use super::passes::Frame;
use crate::Layout;
use crate::ops::scaled_dot_product_attention::forward::Call;
use crate::ops::scaled_dot_product_attention::softmax::fold;
use crate::ops::scaled_dot_product_attention::stack::published;
use crate::ops::shared::canonical::{BLOCK, LANES};

impl Frame<'_> {
    /// The gradient of mask element `element.1` of a mask laid out as `element.0`, from the
    /// formed deltas.
    pub(super) fn mask_gradient(&self, call: &Call, element: (&Layout, usize)) -> f32 {
        let (layout, index) = element;
        let rank = self.prefix.len() + 2;
        let leading = rank - layout.rank();
        let extent = |axis: usize| {
            if axis < self.prefix.len() {
                self.prefix[axis]
            } else if axis == rank - 2 {
                call.queries
            } else {
                call.keys
            }
        };
        let broadcast = |axis: usize| axis < leading || layout.shape()[axis - leading] == 1;

        let count: u128 = (0..rank)
            .filter(|&axis| broadcast(axis))
            .map(|axis| extent(axis) as u128)
            .product();

        let contribution = |mut repetition: u128| {
            let mut element = index as u128;
            let (mut full, mut stride) = (0u128, 1u128);

            for axis in (0..rank).rev() {
                let size = extent(axis) as u128;
                let coordinate = if broadcast(axis) {
                    let coordinate = repetition % size;
                    repetition /= size;
                    coordinate
                } else {
                    let coordinate = element % size;
                    element /= size;
                    coordinate
                };
                full += coordinate * stride;
                stride *= size;
            }

            let key = (full % call.keys as u128) as usize;
            let row = (full / call.keys as u128) as usize;
            let batch = self.batch(call, row / call.queries);
            Pairs {
                call,
                batch: &batch,
            }
            .weight((row % call.queries, key))
        };

        published(sum(count, contribution))
    }
}

/// The canonical sum of `count` terms by index.
pub(super) fn sum(count: u128, value: impl Fn(u128) -> f32) -> f32 {
    let mut stack = [0.0f32; 128];
    let mut occupied = 0u128;
    let mut first = 0u128;

    while first < count {
        let end = count.min(first + BLOCK as u128);
        let mut lanes = [0.0f32; LANES];
        for index in first..end {
            lanes[((index - first) % LANES as u128) as usize] += value(index);
        }

        let mut total = fold(&mut lanes);
        let mut level = 0;
        while occupied & (1u128 << level) != 0 {
            total += stack[level];
            occupied &= !(1u128 << level);
            level += 1;
        }

        stack[level] = total;
        occupied |= 1u128 << level;
        first = end;
    }

    if occupied == 0 {
        return 0.0;
    }

    let lowest = occupied.trailing_zeros() as usize;
    let mut total = stack[lowest];
    let mut higher = occupied & !(1u128 << lowest);
    while higher != 0 {
        let level = higher.trailing_zeros() as usize;
        total += stack[level];
        higher &= higher - 1;
    }

    total
}
