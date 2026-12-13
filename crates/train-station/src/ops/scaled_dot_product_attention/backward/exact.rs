//! Gradients computed a pair at a time, literally from the contract: an excluded pair is
//! never read, the pairs that take part follow IEEE arithmetic in the order the fused
//! passes use, and a row without a maximum above `-inf` gives no gradient.
//!
//! The fused passes multiply an excluded pair's operands by a zero probability, which
//! leaves a sum or a chain unchanged when they are finite: for such calls this walk
//! publishes the bits they do. It exists for the batch matrices whose fused deltas or
//! gradients hold a NaN, and for the float-mask gradient, which is a sum over pairs.

use super::mask::sum;
use super::passes::Frame;
use crate::ops::scaled_dot_product_attention::backward::adjoint::Batch;
use crate::ops::scaled_dot_product_attention::classes::Classes;
use crate::ops::scaled_dot_product_attention::forward::{Call, GROUP};
use crate::ops::scaled_dot_product_attention::softmax::exp;
use crate::ops::scaled_dot_product_attention::stack::published;

/// One batch matrix read a pair at a time. A pair is `(query, key)`.
#[derive(Clone, Copy)]
pub(super) struct Pairs<'call> {
    pub(super) call: &'call Call,
    pub(super) batch: &'call Batch,
}

impl Pairs<'_> {
    /// Whether the pair takes no part in its row.
    fn excluded(&self, pair: (usize, usize)) -> bool {
        let (query, key) = pair;
        (self.call.causal && key > query)
            || self
                .batch
                .mask
                .as_ref()
                // SAFETY: the pair is inside the mask's broadcast extent.
                .is_some_and(|mask| unsafe { mask.excludes(query, key) })
    }

    /// The saved maximum and sum of a row.
    fn statistics(&self, query: usize) -> (f32, f32) {
        // SAFETY: the statistics hold two elements for every row of the batch matrix.
        unsafe {
            let saved = self.batch.statistics.add(2 * query);
            (saved.read(), saved.add(1).read())
        }
    }

    /// The probability of a pair that takes part, from the statistics of its row.
    fn probability(&self, pair: (usize, usize), statistics: (f32, f32)) -> f32 {
        let (query, key) = pair;
        let batch = self.batch;

        let mut score = 0.0f32;
        for dimension in 0..self.call.depth {
            let scaled = batch.query.get(query, dimension) * self.call.scale;
            score = scaled.mul_add(batch.key.get(key, dimension), score);
        }
        if let Some(mask) = &batch.mask {
            // SAFETY: the pair is inside the mask's broadcast extent.
            score = unsafe { mask.masked(pair, score) };
        }

        exp(score - statistics.0) / statistics.1
    }

    /// The output-gradient product of a pair: the ascending chain over the value width.
    fn product(&self, pair: (usize, usize)) -> f32 {
        let (query, key) = pair;
        let value = self
            .batch
            .weighed
            .expect("score adjoints read the values")
            .value;

        let mut product = 0.0f32;
        for column in 0..self.call.values {
            product = self
                .batch
                .seed
                .get(query, column)
                .mul_add(value.get(key, column), product);
        }

        product
    }

    /// A row's delta: the canonical sum, by key index, of `p · dp` over the pairs that
    /// take part.
    fn delta(&self, query: usize) -> f32 {
        let statistics = self.statistics(query);
        if statistics.0 == f32::NEG_INFINITY {
            return 0.0;
        }

        sum(self.call.horizon(query / GROUP) as u128, |key| {
            let pair = (query, key as usize);
            if self.excluded(pair) {
                0.0
            } else {
                self.probability(pair, statistics) * self.product(pair)
            }
        })
    }

    /// The score adjoint of one pair from its row's stored delta: `+0.0` for a pair that
    /// takes no part and in a row without a maximum above `-inf`.
    pub(super) fn weight(&self, pair: (usize, usize)) -> f32 {
        let (query, key) = pair;
        let statistics = self.statistics(query);
        if key >= self.call.horizon(query / GROUP)
            || self.excluded(pair)
            || statistics.0 == f32::NEG_INFINITY
        {
            return 0.0;
        }

        let weighed = self.batch.weighed.expect("score adjoints read the deltas");
        // SAFETY: the deltas hold one formed element for every row of the batch matrix.
        let delta = unsafe { weighed.deltas.add(query).read() };
        self.probability(pair, statistics) * (self.product(pair) - delta)
    }

    /// Forms one row's delta and continues every gradient chain the row takes part in.
    ///
    /// # Safety
    /// The caller owns the batch matrix's deltas and gradient rows, which hold their
    /// chains over every earlier row and batch matrix.
    unsafe fn row(&self, query: usize) {
        let (call, batch) = (self.call, self.batch);
        let statistics = self.statistics(query);
        let mut delta = 0.0;
        if let Some(weighed) = batch.weighed {
            delta = self.delta(query);
            // SAFETY: the caller owns the row's delta.
            unsafe { weighed.deltas.add(query).write(delta) };
        }

        let weighs = batch.query_gradient.is_some() || batch.key_gradient.is_some();
        if statistics.0 == f32::NEG_INFINITY || !(weighs || batch.value_gradient.is_some()) {
            return;
        }

        let continued = |chain: *mut f32, factors: (f32, f32)| {
            // SAFETY: the element is inside a gradient row the caller owns.
            unsafe { chain.write(factors.0.mul_add(factors.1, chain.read())) };
        };
        for key in 0..call.horizon(query / GROUP) {
            let pair = (query, key);
            if self.excluded(pair) {
                continue;
            }

            let probability = self.probability(pair, statistics);
            let weight = if weighs {
                probability * (self.product(pair) - delta)
            } else {
                0.0
            };

            // SAFETY: each row is inside its operand matrix's gradient.
            unsafe {
                for dimension in 0..call.depth {
                    if let Some(target) = batch.query_gradient {
                        let chain = target.rows.add(query * call.depth + dimension);
                        continued(chain, (weight, batch.key.get(key, dimension)));
                    }
                    if let Some(target) = batch.key_gradient {
                        let scaled = batch.query.get(query, dimension) * call.scale;
                        continued(
                            target.rows.add(key * call.depth + dimension),
                            (weight, scaled),
                        );
                    }
                }
                if let Some(target) = batch.value_gradient {
                    for column in 0..call.values {
                        let chain = target.rows.add(key * call.values + column);
                        continued(chain, (probability, batch.seed.get(query, column)));
                    }
                }
            }
        }
    }
}

impl Frame<'_> {
    /// Computes the deltas and gradient rows of one class of batch matrices again, from
    /// their first chain term to their published form.
    ///
    /// # Safety
    /// As for the fused walk of the class, with none of its jobs still running.
    pub(super) unsafe fn exact(&self, call: &Call, unit: (&Classes, usize)) {
        let (units, index) = unit;
        let extents = [
            call.queries * call.depth,
            call.keys * call.depth,
            call.keys * call.values,
        ];

        for ordinal in 0..units.members() {
            let batch = self.batch(call, units.member(index, ordinal));
            let targets = [
                batch.query_gradient,
                batch.key_gradient,
                batch.value_gradient,
            ];

            // SAFETY: the caller owns the class's deltas and gradient matrices; its batch
            // matrices are walked in ascending order, so each chain starts at the first
            // one that reads its operand matrix and is published after the last.
            unsafe {
                for (target, elements) in targets.into_iter().zip(extents) {
                    if let Some(target) = target.filter(|target| !target.resumed) {
                        std::ptr::write_bytes(target.rows, 0, elements);
                    }
                }

                let pairs = Pairs {
                    call,
                    batch: &batch,
                };
                for query in 0..call.queries {
                    pairs.row(query);
                }

                for (operand, target) in targets.into_iter().enumerate() {
                    let Some(target) = target.filter(|target| target.last) else {
                        continue;
                    };
                    for element in 0..extents[operand] {
                        let chain = target.rows.add(element);
                        let value = if operand == 0 {
                            chain.read() * call.scale
                        } else {
                            chain.read()
                        };
                        chain.write(published(value));
                    }
                }
            }
        }
    }
}
