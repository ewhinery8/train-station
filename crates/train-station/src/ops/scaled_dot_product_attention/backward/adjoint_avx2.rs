//! AVX2+FMA passes of the attention adjoint, with the bits of the scalar walks in
//! `adjoint_passes.rs`.
//!
//! Both tile layouts are padded to whole vectors, so every pass is the same walk: lines of
//! whole vectors, where a line is one key of a key-major tile (a vector's lanes are group
//! rows) or one row of a query-major tile (its lanes are keys). Padding elements hold
//! ordinary numbers nothing else reads.

use super::adjoint_passes::{Facts, Pair};
use crate::ops::scaled_dot_product_attention::forward::GROUP;
use crate::ops::scaled_dot_product_attention::kernels::softmax_avx2::{head, raised};
use crate::ops::scaled_dot_product_attention::softmax::{Tile, fold};
use crate::ops::shared::arch;
use crate::ops::shared::canonical::LANES;

/// The whole vectors of a padded tile: `lines` lines `stride` bytes apart, `vectors` vectors
/// each. `across` when a vector's lanes are group rows.
#[derive(Clone, Copy)]
struct Walk {
    lines: usize,
    vectors: usize,
    stride: isize,
    across: bool,
}

impl Walk {
    #[inline(always)]
    fn of(tile: &Tile) -> Self {
        let across = !tile.query_major();
        let (lines, stride) = if across {
            (tile.count, tile.key_stride)
        } else {
            (tile.rows, tile.row_stride)
        };

        Self {
            lines,
            vectors: stride as usize / size_of::<[f32; 8]>(),
            stride,
            across,
        }
    }

    /// One per-row fact as the vector at `(line, vector)`: the rows' own lanes of a key, or
    /// the row's value in every lane.
    ///
    /// # Safety
    /// AVX is enabled in the caller and `at` is inside the walk.
    #[inline(always)]
    unsafe fn held(&self, values: &[f32; GROUP], at: (usize, usize)) -> arch::__m256 {
        // SAFETY: a key-major line holds at most `GROUP` lanes, so the load is inside the
        // array.
        unsafe {
            if self.across {
                arch::_mm256_loadu_ps(values.as_ptr().add(8 * at.1))
            } else {
                arch::_mm256_set1_ps(values[at.0])
            }
        }
    }
}

/// Replaces the tile's scores with probabilities.
///
/// # Safety
/// AVX2 and FMA3 are present. The tile is padded to whole vectors of initialized exclusive
/// elements.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn probabilities(
    tile: &Tile,
    facts: &Facts,
) {
    let walk = Walk::of(tile);

    for line in 0..walk.lines {
        for vector in 0..walk.vectors {
            // SAFETY: the vector is inside the padded tile.
            unsafe {
                let at = (line, vector);
                let maxima = walk.held(&facts.maxima, at);
                let dead = arch::_mm256_cmp_ps::<{ arch::_CMP_EQ_OQ }>(
                    maxima,
                    arch::_mm256_set1_ps(f32::NEG_INFINITY),
                );

                let scores = tile
                    .scores
                    .byte_offset(line as isize * walk.stride)
                    .add(8 * vector);
                let quotients = arch::_mm256_div_ps(
                    raised(arch::_mm256_loadu_ps(scores), maxima, dead),
                    walk.held(&facts.sums, at),
                );
                arch::_mm256_storeu_ps(scores, arch::_mm256_andnot_ps(dead, quotients));
            }
        }
    }
}

/// Each row's sum of `p · dp` over the leaf, in the canonical lane order.
///
/// # Safety
/// AVX2 is present. Both tiles are padded to whole vectors of initialized elements, and
/// `lanes` holds `LANES × GROUP` exclusive elements.
#[target_feature(enable = "avx2")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn products(
    pair: &Pair,
    lanes: *mut f32,
) -> [f32; GROUP] {
    let walk = Walk::of(&pair.adjoints);
    let mut sums = [0.0f32; GROUP];

    // SAFETY: the caller proved both tiles and the lane scratch.
    unsafe {
        if walk.across {
            products_across(pair, lanes, &mut sums);
        } else {
            for (row, sum) in sums.iter_mut().enumerate().take(walk.lines) {
                *sum = products_along(pair, row);
            }
        }
    }

    sums
}

/// Key-major tiles: every canonical lane is a vector across the group's rows.
///
/// # Safety
/// As for [`products`] with key-major tiles.
#[target_feature(enable = "avx2")]
unsafe fn products_across(pair: &Pair, lanes: *mut f32, sums: &mut [f32; GROUP]) {
    let walk = Walk::of(&pair.adjoints);
    let width = 8 * walk.vectors;
    let count = walk.lines;

    // SAFETY: lane `lane` of row vector `vector` is at `lanes + lane * width + 8 * vector`,
    // inside the scratch; every load is one key's lanes of a tile.
    unsafe {
        std::ptr::write_bytes(lanes, 0, LANES.min(count) * width);

        for key in 0..count {
            let offset = key as isize * walk.stride;
            let lane = lanes.add(key % LANES * width);

            for vector in (0..width).step_by(8) {
                let product = arch::_mm256_mul_ps(
                    arch::_mm256_loadu_ps(
                        pair.probabilities.scores.byte_offset(offset).add(vector),
                    ),
                    arch::_mm256_loadu_ps(pair.adjoints.scores.byte_offset(offset).add(vector)),
                );
                let sum = lane.add(vector);
                arch::_mm256_storeu_ps(
                    sum,
                    arch::_mm256_add_ps(arch::_mm256_loadu_ps(sum), product),
                );
            }
        }

        // Lanes no key reached hold the `+0.0` every lane starts from.
        let mut half = LANES / 2;
        while half > 0 {
            for lane in 0..half.min(count.saturating_sub(half)) {
                for vector in (0..width).step_by(8) {
                    let low = lanes.add(lane * width + vector);
                    let high = lanes.add((lane + half) * width + vector);
                    arch::_mm256_storeu_ps(
                        low,
                        arch::_mm256_add_ps(
                            arch::_mm256_loadu_ps(low),
                            arch::_mm256_loadu_ps(high),
                        ),
                    );
                }
            }
            half /= 2;
        }

        std::ptr::copy_nonoverlapping(lanes, sums.as_mut_ptr(), width);
    }
}

/// One row of query-major tiles: eight vectors hold the sixty-four canonical lanes.
///
/// # Safety
/// As for [`products`] with query-major tiles; `row` is inside them.
#[target_feature(enable = "avx2")]
unsafe fn products_along(pair: &Pair, row: usize) -> f32 {
    let walk = Walk::of(&pair.adjoints);
    let count = pair.adjoints.count;
    let offset = row as isize * walk.stride;

    // SAFETY: every load is inside the row's padded vectors.
    unsafe {
        let mut sums = [arch::_mm256_setzero_ps(); 8];

        for vector in 0..count.div_ceil(8) {
            let mut product = arch::_mm256_mul_ps(
                arch::_mm256_loadu_ps(
                    pair.probabilities
                        .scores
                        .byte_offset(offset)
                        .add(8 * vector),
                ),
                arch::_mm256_loadu_ps(pair.adjoints.scores.byte_offset(offset).add(8 * vector)),
            );

            // Padding elements enter as the `+0.0` that leaves a lane's bits alone.
            let live = count - 8 * vector;
            if live < 8 {
                product = arch::_mm256_and_ps(product, arch::_mm256_castsi256_ps(head(live)));
            }

            sums[vector % 8] = arch::_mm256_add_ps(sums[vector % 8], product);
        }

        let mut lanes = [0.0f32; LANES];
        for (register, &sum) in sums.iter().enumerate() {
            arch::_mm256_storeu_ps(lanes.as_mut_ptr().add(8 * register), sum);
        }

        fold(&mut lanes)
    }
}

/// Replaces `dp` with `W = p · (dp - delta)`.
///
/// # Safety
/// AVX2 is present. Both tiles are padded to whole vectors of initialized elements; the
/// adjoints are exclusive.
#[target_feature(enable = "avx2")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn weights(pair: &Pair, facts: &Facts) {
    let walk = Walk::of(&pair.adjoints);

    for line in 0..walk.lines {
        for vector in 0..walk.vectors {
            // SAFETY: the vector is inside both padded tiles.
            unsafe {
                let offset = line as isize * walk.stride;
                let adjoints = pair.adjoints.scores.byte_offset(offset).add(8 * vector);
                let probabilities = pair
                    .probabilities
                    .scores
                    .byte_offset(offset)
                    .add(8 * vector);

                let centered = arch::_mm256_sub_ps(
                    arch::_mm256_loadu_ps(adjoints),
                    walk.held(&facts.deltas, (line, vector)),
                );
                arch::_mm256_storeu_ps(
                    adjoints,
                    arch::_mm256_mul_ps(arch::_mm256_loadu_ps(probabilities), centered),
                );
            }
        }
    }
}

/// The whole vectors of a finished gradient span: times `factor` when one is given, either
/// zero as `+0.0` and any NaN as `f32::NAN`. Returns the elements written and whether any
/// of them is a NaN.
///
/// # Safety
/// AVX2 is present; `span.0` holds `span.1` initialized exclusive elements.
#[target_feature(enable = "avx2")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn published(
    span: (*mut f32, usize),
    factor: Option<f32>,
) -> (usize, bool) {
    let whole = span.1 / 8 * 8;

    // SAFETY: each vector is inside the span.
    unsafe {
        let canonical = arch::_mm256_set1_ps(f32::NAN);
        let zero = arch::_mm256_setzero_ps();
        let mut any = zero;

        for index in (0..whole).step_by(8) {
            let mut lanes = arch::_mm256_loadu_ps(span.0.add(index));
            if let Some(factor) = factor {
                lanes = arch::_mm256_mul_ps(lanes, arch::_mm256_set1_ps(factor));
            }

            lanes = arch::_mm256_add_ps(lanes, zero);
            let unordered = arch::_mm256_cmp_ps::<{ arch::_CMP_UNORD_Q }>(lanes, lanes);
            any = arch::_mm256_or_ps(any, unordered);
            arch::_mm256_storeu_ps(
                span.0.add(index),
                arch::_mm256_blendv_ps(lanes, canonical, unordered),
            );
        }

        (whole, arch::_mm256_movemask_ps(any) != 0)
    }
}
