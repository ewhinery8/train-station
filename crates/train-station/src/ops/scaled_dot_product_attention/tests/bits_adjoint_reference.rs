//! Scalar reference of the fused vector-Jacobian product, written from the numerics
//! contract alone. It shares no kernel code: only `exp` and the published forms of the
//! forward reference.
//!
//! An excluded pair (see the forward reference) takes no part in any sum, and a row whose
//! saved maximum is `-inf` gives no gradient. For every other pair, with `Qs = fl(Q · s)`
//! and the row's saved statistics `(M, Sum)`: `p[q][k] = exp(score[q][k] - M) / Sum`,
//! `dp[q][k]` is the ascending-`v` chain `fma(dO[q][v], V[k][v], ·)`, `delta[q]` is the
//! canonical sum of `p · dp` by key index, and `W = p · (dp - delta)`. Every gradient
//! element is one chain from `+0.0` over the batch matrices that read its operand matrix,
//! in ascending batch order, and within each in ascending key or query order:
//! `dQ[q][d] = s · chain of fma(W[q][k], K[k][d], ·)`,
//! `dK[k][d] = chain of fma(W[q][k], Qs[q][d], ·)` and
//! `dV[k][v] = chain of fma(p[q][k], dO[q][v], ·)`, each over the pairs that take part.
//! A float-mask element is the canonical sum of the `W` of the pairs it broadcasts to, by
//! their row-major index. Every gradient element is published as `+0.0` for either zero
//! and `f32::NAN` for any NaN.

use crate::ops::scaled_dot_product_attention::tests::bits_reference::{
    LEAF, Problem, SUM_LANES, exp, folded, published,
};

/// The canonical sum by index, of the terms that are present: sixty-four lanes within a
/// block of 1024, folded by halves, and the blocks on a binary counter.
pub(in super::super) fn canonical(terms: &[Option<f32>]) -> f32 {
    let mut partials = [0.0f32; 64];
    let mut occupied = 0u64;

    for block in terms.chunks(LEAF) {
        let mut lanes = [0.0f32; SUM_LANES];
        for (index, term) in block.iter().enumerate() {
            if let Some(term) = term {
                lanes[index % SUM_LANES] += term;
            }
        }

        let mut sum = folded(lanes);
        let mut level = 0;
        while occupied & (1 << level) != 0 {
            sum += partials[level];
            occupied &= !(1 << level);
            level += 1;
        }
        partials[level] = sum;
        occupied |= 1 << level;
    }

    if occupied == 0 {
        return 0.0;
    }

    let lowest = occupied.trailing_zeros() as usize;
    let mut result = partials[lowest];
    for (level, &partial) in partials.iter().enumerate().skip(lowest + 1) {
        if occupied & (1 << level) != 0 {
            result += partial;
        }
    }

    result
}

/// A whole call: its batch matrices in ascending order.
pub(in super::super) struct Batched<'operands> {
    pub(in super::super) problems: Vec<Problem<'operands>>,
    /// The forward's `(M, Sum)` of every row of every batch matrix.
    pub(in super::super) statistics: &'operands [f32],
    /// The output's gradient, `queries × values` for every batch matrix.
    pub(in super::super) seed: &'operands [f32],
    /// The query, key and value operand matrix each batch matrix reads.
    pub(in super::super) reads: [Vec<usize>; 3],
}

/// The gradients of a call: one row-major matrix per operand matrix.
#[derive(Default)]
pub(in super::super) struct Gradients {
    pub(in super::super) query: Vec<f32>,
    pub(in super::super) key: Vec<f32>,
    pub(in super::super) value: Vec<f32>,
    /// `W` of every pair of every batch matrix, `queries × keys` each: absent for a pair
    /// that gives no gradient.
    pub(in super::super) weights: Vec<Option<f32>>,
}

/// The probabilities and score adjoints of one batch matrix, `queries × keys` each: absent
/// for an excluded pair and in a row whose maximum is `-inf`.
type Pairs = (Vec<Option<f32>>, Vec<Option<f32>>);

fn pairs(problem: &Problem<'_>, statistics: &[f32], seed: &[f32]) -> Pairs {
    let (queries, keys, values) = (problem.queries, problem.keys, problem.values);
    let mut probabilities = vec![None; queries * keys];
    let mut weights = vec![None; queries * keys];

    for query in 0..queries {
        let (maximum, sum) = (statistics[2 * query], statistics[2 * query + 1]);
        if maximum == f32::NEG_INFINITY {
            continue;
        }
        let scaled = problem.scaled(query);
        let row = query * keys..(query + 1) * keys;

        for key in (0..keys).filter(|&key| problem.participates((query, key))) {
            let score = problem.score(&scaled, (query, key));
            probabilities[row.start + key] = Some(exp(score - maximum) / sum);

            let mut product = 0.0f32;
            for column in 0..values {
                product = seed[query * values + column]
                    .mul_add(problem.value[key * values + column], product);
            }
            weights[row.start + key] = Some(product);
        }

        let terms: Vec<Option<f32>> = row
            .clone()
            .map(|index| Some(probabilities[index]? * weights[index]?))
            .collect();
        let delta = canonical(&terms);
        for index in row {
            weights[index] = probabilities[index]
                .zip(weights[index])
                .map(|(probability, product)| probability * (product - delta));
        }
    }

    (probabilities, weights)
}

/// One gradient's chains. `left[batch]` is `queries × keys`, `right(batch)` the rows it
/// multiplies, and `by_key` whether an element belongs to a key (its chain runs over the
/// query rows) or to a query (its chain runs over the keys).
struct Chains<'call> {
    call: &'call Batched<'call>,
    left: &'call [Vec<Option<f32>>],
    right: &'call dyn Fn(usize) -> Vec<f32>,
    /// Columns of a gradient row.
    width: usize,
    by_key: bool,
    /// The operand matrix each batch matrix reads.
    reads: &'call [usize],
}

impl Chains<'_> {
    fn run(&self) -> Vec<f32> {
        let first = &self.call.problems[0];
        let (queries, keys) = (first.queries, first.keys);
        let rows = if self.by_key { keys } else { queries };
        let matrices = self.reads.iter().max().map_or(0, |&last| last + 1);
        let mut gradient = vec![0.0f32; matrices * rows * self.width];

        for batch in 0..self.call.problems.len() {
            let right = (self.right)(batch);
            let base = self.reads[batch] * rows * self.width;

            for (pair, factor) in self.left[batch].iter().enumerate() {
                let Some(factor) = factor else {
                    continue;
                };
                let (query, key) = (pair / keys, pair % keys);
                let (row, other) = if self.by_key {
                    (key, query)
                } else {
                    (query, key)
                };
                for column in 0..self.width {
                    let chain = &mut gradient[base + row * self.width + column];
                    *chain = factor.mul_add(right[other * self.width + column], *chain);
                }
            }
        }

        gradient
    }
}

/// The contract, one element at a time.
pub(in super::super) fn adjoint(call: &Batched<'_>) -> Gradients {
    let first = &call.problems[0];
    let (queries, values) = (first.queries, first.values);
    let (mut probabilities, mut weights) = (Vec::new(), Vec::new());

    for (batch, problem) in call.problems.iter().enumerate() {
        let statistics = &call.statistics[batch * queries * 2..(batch + 1) * queries * 2];
        let seed = &call.seed[batch * queries * values..(batch + 1) * queries * values];
        let (probability, weight) = pairs(problem, statistics, seed);
        probabilities.push(probability);
        weights.push(weight);
    }

    let scaled = |batch: usize| -> Vec<f32> {
        let problem = &call.problems[batch];
        (0..queries)
            .flat_map(|query| problem.scaled(query))
            .collect()
    };
    let key = |batch: usize| call.problems[batch].key.to_vec();
    let seed =
        |batch: usize| call.seed[batch * queries * values..(batch + 1) * queries * values].to_vec();
    let publish = |gradient: Vec<f32>| gradient.into_iter().map(published).collect::<Vec<_>>();

    let query = Chains {
        call,
        left: &weights,
        right: &key,
        width: first.depth,
        by_key: false,
        reads: &call.reads[0],
    }
    .run();

    Gradients {
        query: query
            .into_iter()
            .map(|chain| published(chain * first.scale))
            .collect(),
        key: publish(
            Chains {
                call,
                left: &weights,
                right: &scaled,
                width: first.depth,
                by_key: true,
                reads: &call.reads[1],
            }
            .run(),
        ),
        value: publish(
            Chains {
                call,
                left: &probabilities,
                right: &seed,
                width: values,
                by_key: true,
                reads: &call.reads[2],
            }
            .run(),
        ),
        weights: weights.concat(),
    }
}
