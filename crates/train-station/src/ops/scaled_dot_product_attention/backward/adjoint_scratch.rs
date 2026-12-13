//! One worker's scratch for the attention adjoint.

use crate::ops::scaled_dot_product_attention::forward::{Call, GROUP};
use crate::ops::shared::canonical::{BLOCK, LANES};

/// One worker's scratch, carved from one span. Every region is written by the job that
/// reads it, so the span needs no initialization.
pub(in crate::ops::scaled_dot_product_attention) struct Scratch {
    /// `GROUP × depth` scaled queries by row, then `depth × GROUP` transposed.
    pub(in crate::ops::scaled_dot_product_attention) queries: *mut f32,
    /// `GROUP × values` output gradients by row, then `values × GROUP` transposed.
    pub(in crate::ops::scaled_dot_product_attention) seeds: *mut f32,
    /// `BLOCK × GROUP` scores, then probabilities, of one leaf.
    pub(in crate::ops::scaled_dot_product_attention) scores: *mut f32,
    /// `BLOCK × GROUP` output-gradient products, then score adjoints, of one leaf.
    pub(in crate::ops::scaled_dot_product_attention) adjoints: *mut f32,
    /// `LANES × GROUP` canonical lane sums of key-major tiles.
    pub(in crate::ops::scaled_dot_product_attention) lanes: *mut f32,
    /// `keys × depth` row-major keys, when a batch gathers them.
    pub(in crate::ops::scaled_dot_product_attention) gathered: *mut f32,
    /// The key matrix `gathered` holds.
    pub(in crate::ops::scaled_dot_product_attention) gathered_from: *const u8,
}

impl Scratch {
    /// F32 elements one worker needs.
    pub(in crate::ops::scaled_dot_product_attention) const fn elements(
        call: &Call,
        gathers: bool,
    ) -> usize {
        let packs = 2 * GROUP * (call.depth + call.values);
        let tiles = 2 * BLOCK * GROUP + LANES * GROUP;
        packs + tiles + if gathers { call.keys * call.depth } else { 0 }
    }

    /// # Safety
    /// `span` holds [`Scratch::elements`] exclusive elements for the same call and gather.
    pub(in crate::ops::scaled_dot_product_attention) const unsafe fn carve(
        span: *mut f32,
        call: &Call,
    ) -> Self {
        // SAFETY: every region is inside the span the caller sized with `elements`.
        unsafe {
            let queries = span;
            let seeds = queries.add(2 * GROUP * call.depth);
            let scores = seeds.add(2 * GROUP * call.values);
            let adjoints = scores.add(BLOCK * GROUP);
            let lanes = adjoints.add(BLOCK * GROUP);

            Self {
                queries,
                seeds,
                scores,
                adjoints,
                lanes,
                gathered: lanes.add(LANES * GROUP),
                gathered_from: std::ptr::null(),
            }
        }
    }
}

/// One team's scratch: a span of [`Scratch::elements`] elements for every rank.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Spans {
    base: *mut f32,
    stride: usize,
}

// SAFETY: the checkout outlives the joined team, and each rank reads and writes only its
// own span.
unsafe impl Send for Spans {}
// SAFETY: as above; the spans themselves are never written through a shared rank.
unsafe impl Sync for Spans {}

impl Spans {
    /// Spans of `stride` elements each, starting at `base`.
    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn new(
        base: *mut f32,
        stride: usize,
    ) -> Self {
        Self { base, stride }
    }

    /// The scratch of one rank.
    ///
    /// # Safety
    /// `rank` is below the team the checkout was sized for, no other thread holds its
    /// span, and `stride` is [`Scratch::elements`] for `call` and its gather.
    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const unsafe fn rank(
        self,
        rank: usize,
        call: &Call,
    ) -> Scratch {
        // SAFETY: the caller proved the rank's span.
        unsafe { Scratch::carve(self.base.add(rank * self.stride), call) }
    }
}
