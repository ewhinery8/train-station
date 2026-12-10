//! Elementwise passes of the attention adjoint over one leaf's tiles, as the contract defines
//! them: the scalar walks every vector pass must reproduce bit for bit.
//!
//! A leaf holds two tiles of one shape: the scores, which become the probabilities
//! `p = exp(score - M) / Sum` from the saved row statistics, and the output-gradient products
//! `dp`, which become the score adjoints `W = p · (dp - delta)`. A row's `delta` is the sum of
//! `p · dp` over its keys in the canonical order: sixty-four lanes by key index within a
//! leaf, folded by halves, and the leaves on a binary counter.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::adjoint_avx2;
use crate::ops::scaled_dot_product_attention::forward::GROUP;
use crate::ops::scaled_dot_product_attention::softmax::{Tile, exp, fold};
use crate::ops::scaled_dot_product_attention::stack;
use crate::ops::shared::canonical::{BLOCK, LANES};
use crate::ops::shared::simd::Isa;

/// Levels a counter of key leaves can reach on any address space.
const LEVELS: usize = (usize::BITS - BLOCK.ilog2()) as usize;

/// What a group's rows carry into every pass, one lane per row. Lanes past the group's rows
/// hold a zero maximum, a unit sum and a zero delta, so padding lanes stay ordinary numbers.
#[derive(Clone, Copy, Debug)]
pub(in crate::ops::scaled_dot_product_attention) struct Facts {
    pub(in crate::ops::scaled_dot_product_attention) maxima: [f32; GROUP],
    pub(in crate::ops::scaled_dot_product_attention) sums: [f32; GROUP],
    pub(in crate::ops::scaled_dot_product_attention) deltas: [f32; GROUP],
}

/// One leaf's two tiles, of one shape.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Pair {
    pub(in crate::ops::scaled_dot_product_attention) probabilities: Tile,
    pub(in crate::ops::scaled_dot_product_attention) adjoints: Tile,
}

/// Replaces the tile's scores with probabilities: `+0.0` under a `-inf` maximum, otherwise
/// `exp(score - maximum) / sum`.
///
/// # Safety
/// The host supports `isa`, with FMA3 when it is AVX2 or AVX-512, and the tile is then
/// padded to whole vectors. The tile holds initialized exclusive scores.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn probabilities(
    isa: Option<Isa>,
    tile: &Tile,
    facts: &Facts,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if matches!(isa, Some(Isa::Avx2 | Isa::Avx512)) {
            // SAFETY: the caller proved the features and the padded tile.
            unsafe { adjoint_avx2::probabilities(tile, facts) };
            return;
        }
    }
    let _ = isa;

    for row in 0..tile.rows {
        let (maximum, sum) = (facts.maxima[row], facts.sums[row]);

        for key in 0..tile.count {
            // SAFETY: the element is inside the tile.
            unsafe {
                let score = tile.element(row, key);
                score.write(if maximum == f32::NEG_INFINITY {
                    0.0
                } else {
                    exp(score.read() - maximum) / sum
                });
            }
        }
    }
}

/// Each row's sum of `p · dp` over the leaf, in the canonical lane order.
///
/// # Safety
/// As for [`probabilities`] for both tiles; `lanes` holds `LANES × GROUP` exclusive elements.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn products(
    isa: Option<Isa>,
    pair: &Pair,
    lanes: *mut f32,
) -> [f32; GROUP] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if matches!(isa, Some(Isa::Avx2 | Isa::Avx512)) {
            // SAFETY: the caller proved the features, the padded tiles and the lane scratch.
            return unsafe { adjoint_avx2::products(pair, lanes) };
        }
    }
    let _ = (isa, lanes);

    let mut sums = [0.0f32; GROUP];
    for (row, sum) in sums.iter_mut().enumerate().take(pair.adjoints.rows) {
        let mut lanes = [0.0f32; LANES];

        for key in 0..pair.adjoints.count {
            // SAFETY: the element is inside both tiles.
            let (probability, adjoint) = unsafe {
                (
                    pair.probabilities.element(row, key).read(),
                    pair.adjoints.element(row, key).read(),
                )
            };
            lanes[key % LANES] += probability * adjoint;
        }

        *sum = fold(&mut lanes);
    }

    sums
}

/// Replaces `dp` with `W = p · (dp - delta)`.
///
/// # Safety
/// As for [`probabilities`] for both tiles.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn weights(
    isa: Option<Isa>,
    pair: &Pair,
    facts: &Facts,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if matches!(isa, Some(Isa::Avx2 | Isa::Avx512)) {
            // SAFETY: the caller proved the features and the padded tiles.
            unsafe { adjoint_avx2::weights(pair, facts) };
            return;
        }
    }
    let _ = isa;

    for row in 0..pair.adjoints.rows {
        for key in 0..pair.adjoints.count {
            // SAFETY: the element is inside both tiles.
            unsafe {
                let adjoint = pair.adjoints.element(row, key);
                let probability = pair.probabilities.element(row, key).read();
                adjoint.write(probability * (adjoint.read() - facts.deltas[row]));
            }
        }
    }
}

/// Finishes `span.1` gradient elements in place: times `factor` when one is given, either
/// zero as `+0.0` and any NaN as `f32::NAN`. Returns whether any element is a NaN.
///
/// # Safety
/// The host supports `isa`. `span.0` holds `span.1` initialized exclusive elements.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn published(
    isa: Option<Isa>,
    span: (*mut f32, usize),
    factor: Option<f32>,
) -> bool {
    // SAFETY: the caller proved the span; AVX2 is present on the vector path.
    unsafe {
        let (done, mut unordered) = match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx2 | Isa::Avx512) => adjoint_avx2::published(span, factor),
            _ => (0, false),
        };

        for index in done..span.1 {
            let element = span.0.add(index);
            let value = match factor {
                Some(factor) => element.read() * factor,
                None => element.read(),
            };
            unordered |= value.is_nan();
            element.write(stack::published(value));
        }

        unordered
    }
}

/// The binary counter of leaf sums of one group's rows: level `n` holds the sum of `2^n`
/// leaves.
pub(in crate::ops::scaled_dot_product_attention) struct Counter {
    partials: [[f32; GROUP]; LEVELS],
    occupied: usize,
}

impl Counter {
    pub(in crate::ops::scaled_dot_product_attention) const fn new() -> Self {
        Self {
            partials: [[0.0; GROUP]; LEVELS],
            occupied: 0,
        }
    }

    /// Adds the next leaf's sums, carrying through every occupied level.
    pub(in crate::ops::scaled_dot_product_attention) fn push(&mut self, mut sums: [f32; GROUP]) {
        let mut level = 0;
        while self.occupied & (1 << level) != 0 {
            for (sum, partial) in sums.iter_mut().zip(&self.partials[level]) {
                *sum += partial;
            }
            self.occupied &= !(1 << level);
            level += 1;
        }

        self.partials[level] = sums;
        self.occupied |= 1 << level;
    }

    /// The rows' sums over every leaf pushed: the lowest occupied level plus each higher one
    /// in ascending order, or `+0.0` without a leaf.
    pub(in crate::ops::scaled_dot_product_attention) fn fold(&self) -> [f32; GROUP] {
        if self.occupied == 0 {
            return [0.0; GROUP];
        }

        let lowest = self.occupied.trailing_zeros() as usize;
        let mut sums = self.partials[lowest];
        let mut higher = self.occupied & !(1 << lowest);

        while higher != 0 {
            let level = higher.trailing_zeros() as usize;
            for (sum, partial) in sums.iter_mut().zip(&self.partials[level]) {
                *sum += partial;
            }
            higher &= higher - 1;
        }

        sums
    }
}
