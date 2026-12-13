//! Exact per-element partial sums behind the F64 gradient targets.

use super::Target;
use crate::correctness::oracle::ddouble::DoubleDouble;

/// Accumulates exact partials per operand element.
pub(super) struct Accumulator {
    exact: Vec<DoubleDouble>,
    absolute: Vec<DoubleDouble>,
    count: Vec<usize>,
    /// Set while every partial landed was exactly the seed (a pass-through).
    passthrough: Vec<Option<f64>>,
}

impl Accumulator {
    pub(super) fn new(len: usize) -> Self {
        Self {
            exact: vec![DoubleDouble::zero(); len],
            absolute: vec![DoubleDouble::zero(); len],
            count: vec![0; len],
            passthrough: vec![None; len],
        }
    }

    pub(super) fn add(&mut self, index: usize, term: DoubleDouble) {
        self.exact[index] = self.exact[index].add(term);

        let magnitude = if term.hi() < 0.0 || (term.hi() == 0.0 && term.lo() < 0.0) {
            term.neg()
        } else {
            term
        };
        self.absolute[index] = self.absolute[index].add(magnitude);
        self.count[index] += 1;
    }

    /// A term that is exactly `value` (the seed or its negation): kept bit-exact when alone.
    pub(super) fn add_exact(&mut self, index: usize, value: f64) {
        self.passthrough[index] = if self.count[index] == 0 {
            Some(value)
        } else {
            None
        };
        self.add(index, DoubleDouble::from_f64(value));
    }

    /// Targets of a slot stored in F64 whose gradient the F32 computation produced (the cotangent
    /// of a rank-zero F64 operand narrowed to F32): `roundings` F32 operations per partial and
    /// the canonical F32 reduction, widened exactly.
    pub(super) fn targets_f32_math(&self, roundings: u64) -> Vec<Target> {
        (0..self.exact.len())
            .map(|index| {
                if self.count[index] == 0 {
                    return Target::Bits(0.0f64.to_bits());
                }
                if let Some(value) = self.passthrough[index].filter(|_| self.count[index] == 1) {
                    return Target::Bits(value.to_bits());
                }

                Target::Bounded {
                    exact: self.exact[index],
                    abs_sum: self.absolute[index].value(),
                    depth: 0,
                    f32_depth: train_station::canonical_sum_depth(self.count[index]) + roundings,
                }
            })
            .collect()
    }

    /// Targets with `roundings` extra operations per partial (the candidate's own rounding).
    pub(super) fn targets(&self, roundings: u64, narrow: bool) -> Vec<Target> {
        (0..self.exact.len())
            .map(|index| {
                if self.count[index] == 0 {
                    return Target::Bits(0.0f64.to_bits());
                }
                if let Some(value) = self.passthrough[index].filter(|_| self.count[index] == 1) {
                    return if narrow {
                        Target::Narrow(value)
                    } else {
                        Target::Bits(value.to_bits())
                    };
                }

                Target::Bounded {
                    exact: self.exact[index],
                    abs_sum: self.absolute[index].value(),
                    depth: train_station::canonical_sum_depth_f64(self.count[index]) + roundings,
                    f32_depth: u64::from(narrow),
                }
            })
            .collect()
    }

    /// Targets of one fused chain over an element's partials (a contraction over the rows).
    pub(super) fn chain_targets(&self) -> Vec<Target> {
        (0..self.exact.len())
            .map(|index| {
                if self.count[index] == 0 {
                    return Target::Bits(0.0f64.to_bits());
                }

                Target::Bounded {
                    exact: self.exact[index],
                    abs_sum: self.absolute[index].value(),
                    depth: train_station::contraction_depth(self.count[index]),
                    f32_depth: 0,
                }
            })
            .collect()
    }

    /// A whole dot product of `length` terms lands on one element.
    pub(super) fn add_with_magnitude(
        &mut self,
        index: usize,
        dot: DoubleDouble,
        magnitude: DoubleDouble,
        _length: usize,
    ) {
        self.exact[index] = self.exact[index].add(dot);
        self.absolute[index] = self.absolute[index].add(magnitude);
        self.count[index] += 1;
    }

    /// Targets whose depth is the dot length plus the reduction over repeated batches, or
    /// one chain over every batch when a right operand carries no batch (the folded
    /// gradient), whichever is deeper.
    pub(super) fn contraction_targets(&self, length: u64, narrow: bool) -> Vec<Target> {
        (0..self.exact.len())
            .map(|index| {
                if self.count[index] == 0 {
                    return Target::Bits(0.0f64.to_bits());
                }

                Target::Bounded {
                    exact: self.exact[index],
                    abs_sum: self.absolute[index].value(),
                    depth: (train_station::contraction_depth(length as usize)
                        + train_station::canonical_sum_depth_f64(self.count[index])
                        + 1)
                    .max(train_station::contraction_depth(
                        length as usize * self.count[index],
                    )),
                    f32_depth: u64::from(narrow),
                }
            })
            .collect()
    }
}
