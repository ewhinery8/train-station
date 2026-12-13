//! Scalar reference of the fused forward, written from the numerics contract alone. It
//! shares no kernel code: only the exponential on the scalar lane, which is the contract's
//! definition of `exp`.
//!
//! A pair `(q, k)` is excluded where a Boolean mask is clear, where a float mask element
//! is exactly `-inf`, and under the causal rule where `k > q`. An excluded pair takes no
//! part in its row: nothing of its key, its value or its score is read. Every other pair
//! follows IEEE arithmetic. With `Qs = fl(Q · s)`, its score is the ascending-depth chain
//! `fma(Qs[q][d], K[k][d], ·)` from `+0.0`, plus the float mask element when there is one.
//!
//! Keys are taken in leaves of 1024 by key index. A leaf's maximum runs over its pairs in
//! key order from `-inf` (the first NaN wins, a tie keeps the earlier value). A pair's
//! weight is `exp(score - maximum)`, or `+0.0` under a `-inf` maximum; the weights are
//! summed in sixty-four lanes by key index and folded by halves; and each output column is
//! the ascending-key chain `fma(weight[k], V[k][v], ·)` from `+0.0`. Leaves combine on a
//! binary counter, earlier keys on the left, and the row divides by its sum. A row whose
//! maximum is `-inf` (no pair takes part, or every score is `-inf`) is the empty sum.
//!
//! A published output is `+0.0` for either zero and `f32::NAN` for any NaN. A published
//! statistic is `f32::NAN` for any NaN.

use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;

pub(in super::super) const LEAF: usize = 1024;
pub(in super::super) const SUM_LANES: usize = 64;

/// One matrix of the batch as logical row-major elements.
#[derive(Clone, Copy)]
pub(in super::super) struct Problem<'operands> {
    pub(in super::super) queries: usize,
    pub(in super::super) keys: usize,
    pub(in super::super) depth: usize,
    pub(in super::super) values: usize,
    pub(in super::super) query: &'operands [f32],
    pub(in super::super) key: &'operands [f32],
    pub(in super::super) value: &'operands [f32],
    /// Mask elements, `queries × keys`: a float mask's own, and for a Boolean mask `-inf`
    /// where it is clear.
    pub(in super::super) mask: Option<&'operands [f32]>,
    /// Whether the mask is Boolean: a set element then leaves its score as it is.
    pub(in super::super) boolean: bool,
    pub(in super::super) causal: bool,
    pub(in super::super) scale: f32,
}

impl Problem<'_> {
    /// Whether the pair takes part in its row.
    pub(in super::super) fn participates(&self, pair: (usize, usize)) -> bool {
        let (query, key) = pair;
        let closed = |mask: &[f32]| mask[query * self.keys + key] == f32::NEG_INFINITY;
        !(self.causal && key > query) && !self.mask.is_some_and(closed)
    }

    /// The row's `fl(Q · s)`.
    pub(in super::super) fn scaled(&self, query: usize) -> Vec<f32> {
        self.query[query * self.depth..(query + 1) * self.depth]
            .iter()
            .map(|&element| element * self.scale)
            .collect()
    }

    /// The score of a pair that takes part, from the row's scaled query.
    pub(in super::super) fn score(&self, scaled: &[f32], pair: (usize, usize)) -> f32 {
        let (query, key) = pair;
        let mut score = 0.0f32;
        for (dimension, &factor) in scaled.iter().enumerate() {
            score = factor.mul_add(self.key[key * self.depth + dimension], score);
        }

        match self.mask {
            Some(mask) if !self.boolean => score + mask[query * self.keys + key],
            _ => score,
        }
    }
}

/// Output rows and `(maximum, sum)` statistics, row-major.
#[derive(Default)]
pub(in super::super) struct Solved {
    pub(in super::super) output: Vec<f32>,
    pub(in super::super) statistics: Vec<f32>,
}

pub(in super::super) fn exp(value: f32) -> f32 {
    let mut result = 0.0f32;
    // SAFETY: the scalar lane stores its one element into the local.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut result) };
    result
}

/// A published statistic.
pub(in super::super) fn canonical(value: f32) -> f32 {
    if value.is_nan() { f32::NAN } else { value }
}

/// A published output or gradient element.
pub(in super::super) fn published(value: f32) -> f32 {
    canonical(value + 0.0)
}

fn first_max(left: f32, right: f32) -> f32 {
    if left.is_nan() {
        return left;
    }
    if right.is_nan() {
        return right;
    }
    if left >= right { left } else { right }
}

/// A leaf, or several combined: the maximum, the sum and the value sums under it.
struct Triple {
    maximum: f32,
    sum: f32,
    output: Vec<f32>,
}

/// Earlier keys on the left; two rounded products and one rounded sum per element.
fn combine(left: &Triple, right: &Triple) -> Triple {
    let maximum = if left.maximum.is_nan() || right.maximum.is_nan() {
        f32::NAN
    } else if left.maximum >= right.maximum {
        left.maximum
    } else {
        right.maximum
    };
    let (left_scale, right_scale) = if maximum == f32::NEG_INFINITY {
        (1.0, 1.0)
    } else {
        (exp(left.maximum - maximum), exp(right.maximum - maximum))
    };

    Triple {
        maximum,
        sum: left.sum * left_scale + right.sum * right_scale,
        output: left
            .output
            .iter()
            .zip(&right.output)
            .map(|(&earlier, &later)| earlier * left_scale + later * right_scale)
            .collect(),
    }
}

/// Sixty-four lanes folded by halves.
pub(in super::super) fn folded(mut lanes: [f32; SUM_LANES]) -> f32 {
    let mut half = SUM_LANES / 2;
    while half > 0 {
        for lane in 0..half {
            lanes[lane] += lanes[lane + half];
        }
        half /= 2;
    }

    lanes[0]
}

/// One leaf of one query row: `row` is the query and its scaled elements, `keys` the
/// leaf's first key and key count. A leaf none of whose pairs takes part is
/// `(-inf, +0.0, +0.0)`.
fn leaf(problem: &Problem<'_>, row: (usize, &[f32]), keys: (usize, usize)) -> Triple {
    let (query, scaled) = row;
    let (first, count) = keys;

    let scores: Vec<Option<f32>> = (first..first + count)
        .map(|key| {
            let pair = (query, key);
            problem
                .participates(pair)
                .then(|| problem.score(scaled, pair))
        })
        .collect();
    let maximum = scores
        .iter()
        .flatten()
        .fold(f32::NEG_INFINITY, |maximum, &score| {
            first_max(maximum, score)
        });

    let mut lanes = [0.0f32; SUM_LANES];
    let mut output = vec![0.0f32; problem.values];
    for (index, score) in scores.iter().enumerate() {
        let Some(score) = score else {
            continue;
        };
        let weight = if maximum == f32::NEG_INFINITY {
            0.0
        } else {
            exp(score - maximum)
        };

        lanes[index % SUM_LANES] += weight;
        for (column, chain) in output.iter_mut().enumerate() {
            *chain = weight.mul_add(
                problem.value[(first + index) * problem.values + column],
                *chain,
            );
        }
    }

    Triple {
        maximum,
        sum: folded(lanes),
        output,
    }
}

/// One query row: the leaves of every key on a binary counter, level `n` holding `2^n`
/// leaves.
fn row(problem: &Problem<'_>, query: usize) -> Triple {
    let scaled = problem.scaled(query);

    let mut levels: Vec<Option<Triple>> = Vec::new();
    for first in (0..problem.keys).step_by(LEAF) {
        let count = (problem.keys - first).min(LEAF);
        let mut carried = leaf(problem, (query, &scaled), (first, count));
        let mut level = 0;
        loop {
            if level == levels.len() {
                levels.push(None);
            }
            match levels[level].take() {
                Some(earlier) => carried = combine(&earlier, &carried),
                None => break,
            }
            level += 1;
        }
        levels[level] = Some(carried);
    }

    let mut total: Option<Triple> = None;
    for stacked in levels.into_iter().flatten() {
        total = Some(match total {
            Some(later) => combine(&stacked, &later),
            None => stacked,
        });
    }

    total.unwrap_or(Triple {
        maximum: f32::NEG_INFINITY,
        sum: 0.0,
        output: vec![0.0; problem.values],
    })
}

/// The contract, one query row at a time.
pub(in super::super) fn forward(problem: &Problem<'_>) -> Solved {
    let mut solved = Solved::default();

    for query in 0..problem.queries {
        let total = row(problem, query);
        for &sum in &total.output {
            let quotient = if total.maximum == f32::NEG_INFINITY {
                0.0
            } else {
                sum / total.sum
            };
            solved.output.push(published(quotient));
        }
        solved.statistics.push(canonical(total.maximum));
        solved.statistics.push(canonical(total.sum));
    }

    solved
}
