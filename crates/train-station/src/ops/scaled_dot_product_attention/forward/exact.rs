//! One query row computed a pair at a time, literally from the contract: an excluded pair
//! is never read, the pairs that take part follow IEEE arithmetic in the order the fused
//! passes use, and a row without a maximum above `-inf` is `+0.0`.
//!
//! The fused passes multiply an excluded pair's value by a zero probability, which leaves
//! a chain unchanged when the value is finite: for such rows this walk publishes the bits
//! they do. It exists for the rows whose fused result holds a NaN.

use super::{Batch, Call, GROUP, Scratch};
use crate::ops::scaled_dot_product_attention::softmax::{self, LeafStatistics};
use crate::ops::scaled_dot_product_attention::stack::{Block, Levels, Published, publish};
use crate::ops::shared::canonical::BLOCK;

/// Recomputes row `job.0` of the batch matrix and publishes it.
///
/// # Safety
/// As for [`super::group`], once the row's group has published: the group's scratch, the
/// gathered values aside, is free.
pub(super) unsafe fn row(call: &Call, batch: &Batch, job: (usize, &Scratch)) {
    let (query, scratch) = job;
    let horizon = call.horizon(query / GROUP);
    let excluded = |key: usize| {
        (call.causal && key > query)
            // SAFETY: the pair is inside the mask's broadcast extent.
            || batch.mask.as_ref().is_some_and(|mask| unsafe { mask.excludes(query, key) })
    };

    // SAFETY: the caller proved the operands, the published row and the scratch; one row
    // of scaled queries, one leaf of scores and one row of value sums fit their regions.
    unsafe {
        for dimension in 0..call.depth {
            let scaled = batch.query.get(query, dimension) * call.scale;
            scratch.queries.add(dimension).write(scaled);
        }

        let block = Block {
            outputs: scratch.current,
            rows: 1,
            values: call.values,
            isa: None,
        };
        let mut levels = Levels::new(scratch.levels, scratch.statistics);
        let mut statistics = LeafStatistics {
            maxima: [f32::NEG_INFINITY; GROUP],
            sums: [0.0; GROUP],
        };

        for first in (0..horizon).step_by(BLOCK) {
            let count = (horizon - first).min(BLOCK);

            for index in 0..count {
                let key = first + index;
                let score = if excluded(key) {
                    f32::NEG_INFINITY
                } else {
                    let mut chain = 0.0f32;
                    for dimension in 0..call.depth {
                        chain = scratch
                            .queries
                            .add(dimension)
                            .read()
                            .mul_add(batch.key.get(key, dimension), chain);
                    }
                    match &batch.mask {
                        Some(mask) => mask.masked((query, key), chain),
                        None => chain,
                    }
                };
                scratch.scores.add(index).write(score);
            }

            let (maximum, sum) = softmax::row(scratch.scores, size_of::<f32>() as isize, count);
            (statistics.maxima[0], statistics.sums[0]) = (maximum, sum);

            std::ptr::write_bytes(scratch.current, 0, call.values);
            for index in (0..count).filter(|&index| !excluded(first + index)) {
                let weight = scratch.scores.add(index).read();
                for column in 0..call.values {
                    let chain = scratch.current.add(column);
                    chain.write(
                        weight.mul_add(batch.value.get(first + index, column), chain.read()),
                    );
                }
            }

            if horizon > BLOCK {
                levels.push(&block, &mut statistics);
            }
        }

        if horizon > BLOCK {
            levels.fold(&block, &mut statistics);
        }
        if statistics.maxima[0] == f32::NEG_INFINITY {
            // No pair of the row has a score above `-inf`: its weights are an empty sum.
            std::ptr::write_bytes(scratch.current, 0, call.values);
        }

        let published = Published {
            outputs: batch.published.outputs.add(query * call.values),
            statistics: batch.published.statistics.add(query * 2),
        };
        publish(&block, &statistics, published);
    }
}
