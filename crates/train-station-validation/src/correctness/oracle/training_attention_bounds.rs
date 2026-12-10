//! Rounded online attention enclosure with independent full-row derivative identities.
use crate::contract::AttentionWords;
use crate::correctness::oracle::score::ScoredCase;
use crate::correctness::oracle::training_attention::{Geometry, empty, output_shape};
use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::{Interval, points, sum_f32, tree};
use crate::correctness::oracle::training_primitive_bounds::dot;

#[derive(Clone)]
struct Statistics {
    maximum: Interval,
    sum: Interval,
    weighted: Vec<Interval>,
}

fn max(values: &[Interval]) -> Interval {
    if values
        .iter()
        .any(|value| value.lo.is_nan() || value.hi.is_nan())
    {
        return Interval::point(f64::NAN);
    }

    Interval {
        lo: values
            .iter()
            .map(|value| value.lo)
            .fold(f64::NEG_INFINITY, f64::max),
        hi: values
            .iter()
            .map(|value| value.hi)
            .fold(f64::NEG_INFINITY, f64::max),
    }
}

fn all_masked(value: Interval) -> bool {
    value.lo == f64::NEG_INFINITY && value.hi == f64::NEG_INFINITY
}

impl Statistics {
    fn combine(left: Self, right: Self) -> Self {
        let maximum = max(&[left.maximum, right.maximum]);
        let factors = if all_masked(maximum) {
            [Interval::point(1.0); 2]
        } else {
            [
                left.maximum.sub(maximum).f32().exp(),
                right.maximum.sub(maximum).f32().exp(),
            ]
        };

        let combine = |left: Interval, right: Interval| {
            left.mul(factors[0])
                .f32()
                .add(right.mul(factors[1]).f32())
                .f32()
        };

        Self {
            maximum,
            sum: combine(left.sum, right.sum),
            weighted: left
                .weighted
                .into_iter()
                .zip(right.weighted)
                .map(|(left, right)| combine(left, right))
                .collect(),
        }
    }
}

/// Inputs, geometry, attention words and the two score pre-scales of one case.
struct Case<'a> {
    inputs: &'a [Vec<f32>],
    geometry: Geometry<'a>,
    words: [u64; 3],
    root: Interval,
    qroot: Interval,
}

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    let (_, inputs, shapes, attributes) = case;
    let words = AttentionWords::decode(attributes).ok()?.0;

    if empty(shapes) {
        return Some(empty_bounds(inputs, shapes, seed));
    }

    let geometry = Geometry::new(shapes, words[0] & 4 != 0)?;
    let (root, qroot) = prescales(words, geometry.depth);

    let case = Case {
        inputs,
        geometry,
        words,
        root,
        qroot,
    };
    let geometry = &case.geometry;
    let mut output =
        vec![Interval::point(0.0); geometry.batches * geometry.queries * geometry.values];
    let mut contributions: Vec<Vec<Vec<Interval>>> = inputs
        .iter()
        .map(|input| vec![Vec::new(); input.len()])
        .collect();

    for batch in 0..geometry.batches {
        let mut probabilities = Vec::with_capacity(geometry.queries);
        let mut score_gradients = Vec::with_capacity(geometry.queries);

        for query in 0..geometry.queries {
            let scores = case.scores(batch, query);
            let statistics = case.statistics(batch, &scores);

            for (column, &weighted) in statistics.weighted.iter().enumerate() {
                output[(batch * geometry.queries + query) * geometry.values + column] =
                    if all_masked(statistics.maximum) {
                        weighted
                    } else {
                        weighted.div(statistics.sum).f32()
                    };
            }

            let row: Vec<_> = scores
                .iter()
                .map(|&score| {
                    if all_masked(statistics.maximum) {
                        Interval::point(0.0)
                    } else {
                        score
                            .sub(statistics.maximum)
                            .f32()
                            .exp()
                            .div(statistics.sum)
                            .f32()
                    }
                })
                .collect();

            if let Some(seed) = seed {
                score_gradients.push(case.score_gradient_row(batch, query, &row, seed));
            }

            probabilities.push(row);
        }

        if let Some(seed) = seed {
            case.collect_contributions(
                batch,
                (&probabilities, &score_gradients),
                seed,
                &mut contributions,
            );
        }
    }

    Some(Bounds {
        output,
        gradients: contributions
            .into_iter()
            .map(|slots| slots.into_iter().map(|terms| sum_f32(&terms)).collect())
            .collect(),
    })
}

/// Result for a case with an empty output: every term is a signed-zero product.
fn empty_bounds(inputs: &[Vec<f32>], shapes: &[Vec<usize>], seed: Option<&[f32]>) -> Bounds {
    let total = inputs[..3]
        .iter()
        .map(|input| sum_f32(&points(input)))
        .reduce(|left, right| left.add(right).f32())
        .unwrap_or(Interval::point(0.0));
    let result = Interval::point(0.0)
        .add(total.mul(Interval::point(0.0)).f32())
        .f32();

    let derivative = seed.map_or(Interval::point(0.0), |seed| {
        sum_f32(&points(seed)).mul(Interval::point(0.0)).f32()
    });

    Bounds {
        output: vec![result; output_shape(shapes).iter().product()],
        gradients: inputs
            .iter()
            .enumerate()
            .map(|(slot, input)| {
                vec![
                    if slot < 3 {
                        derivative
                    } else {
                        Interval::point(0.0)
                    };
                    input.len()
                ]
            })
            .collect(),
    }
}

/// The signed square-root pre-scales `(root, qroot)` of the score scale.
fn prescales(words: [u64; 3], depth: usize) -> (Interval, Interval) {
    let scale = if depth == 0 {
        Interval::point(1.0)
    } else if words[0] & 2 != 0 {
        Interval::point(f64::from_bits(words[2]))
    } else {
        Interval::point(1.0).div(Interval::point(depth as f64).sqrt())
    };

    let negative = scale.hi < 0.0;
    let magnitude = if negative {
        Interval::point(0.0).sub(scale)
    } else {
        scale
    };

    let root = magnitude.sqrt().f32();
    let qroot = if negative {
        Interval::point(0.0).sub(root)
    } else {
        root
    };

    (root, qroot)
}

impl Case<'_> {
    fn matrix(&self, slot: usize, coordinate: (usize, usize, usize)) -> Interval {
        Interval::point(f64::from(
            self.inputs[slot][self.geometry.index(slot, coordinate)],
        ))
    }

    /// Masked, causal and pre-scaled scores of one query row.
    fn scores(&self, batch: usize, query: usize) -> Vec<Interval> {
        let (geometry, words, inputs) = (&self.geometry, self.words, self.inputs);
        (0..geometry.keys)
            .map(|key| {
                let score = dot((0..geometry.depth).map(|depth| {
                    (
                        self.matrix(0, (batch, query, depth)).mul(self.qroot).f32(),
                        self.matrix(1, (batch, key, depth)).mul(self.root).f32(),
                    )
                }));

                let mask = if words[1] == 1 {
                    if inputs[3][geometry.mask((batch, query, key))] == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    }
                } else if words[1] == 2 {
                    f64::from(inputs[3][geometry.mask((batch, query, key))])
                } else {
                    0.0
                };

                let score = if words[1] != 0 {
                    score.add(Interval::point(mask)).f32()
                } else {
                    score
                };

                if words[0] & 1 != 0 && key > query {
                    score.add(Interval::point(f64::NEG_INFINITY)).f32()
                } else {
                    score
                }
            })
            .collect()
    }

    /// Online-softmax statistics of one score row: per-block statistics combined by the tree.
    fn statistics(&self, batch: usize, scores: &[Interval]) -> Statistics {
        let geometry = &self.geometry;

        let blocks: Vec<_> = scores
            .chunks(1024)
            .enumerate()
            .map(|(block, scores)| {
                let maximum = max(scores);
                let exponentials: Vec<_> = scores
                    .iter()
                    .map(|&score| {
                        if all_masked(maximum) {
                            Interval::point(0.0)
                        } else {
                            score.sub(maximum).f32().exp()
                        }
                    })
                    .collect();

                let weighted = (0..geometry.values)
                    .map(|column| {
                        dot(exponentials.iter().enumerate().map(|(key, &probability)| {
                            (
                                probability,
                                self.matrix(2, (batch, block * 1024 + key, column)),
                            )
                        }))
                    })
                    .collect();

                Statistics {
                    maximum,
                    sum: sum_f32(&exponentials),
                    weighted,
                }
            })
            .collect();

        tree(
            &blocks,
            Statistics {
                maximum: Interval::point(f64::NEG_INFINITY),
                sum: Interval::point(0.0),
                weighted: vec![Interval::point(0.0); geometry.values],
            },
            Statistics::combine,
        )
    }

    /// Score gradients of one query row from its probabilities and the upstream seed.
    fn score_gradient_row(
        &self,
        batch: usize,
        query: usize,
        probabilities: &[Interval],
        seed: &[f32],
    ) -> Vec<Interval> {
        let geometry = &self.geometry;

        let upstream: Vec<_> = (0..geometry.keys)
            .map(|key| {
                dot((0..geometry.values).map(|column| {
                    (
                        Interval::point(f64::from(
                            seed[(batch * geometry.queries + query) * geometry.values + column],
                        )),
                        self.matrix(2, (batch, key, column)),
                    )
                }))
            })
            .collect();

        let products: Vec<_> = probabilities
            .iter()
            .zip(&upstream)
            .map(|(&probability, &upstream)| probability.mul(upstream).f32())
            .collect();
        let delta = sum_f32(&products);

        (0..geometry.keys)
            .map(|key| probabilities[key].mul(upstream[key].sub(delta).f32()).f32())
            .collect()
    }

    /// Per-element gradient terms of one batch for the query, key, value and mask inputs.
    fn collect_contributions(
        &self,
        batch: usize,
        (probabilities, score_gradients): (&[Vec<Interval>], &[Vec<Interval>]),
        seed: &[f32],
        contributions: &mut [Vec<Vec<Interval>>],
    ) {
        let geometry = &self.geometry;
        let (root, qroot) = (self.root, self.qroot);

        for query in 0..geometry.queries {
            for depth in 0..geometry.depth {
                let value = dot((0..geometry.keys).map(|key| {
                    (
                        score_gradients[query][key],
                        self.matrix(1, (batch, key, depth)).mul(root).f32(),
                    )
                }))
                .mul(qroot)
                .f32();
                contributions[0][geometry.index(0, (batch, query, depth))].push(value);
            }
        }

        for key in 0..geometry.keys {
            for depth in 0..geometry.depth {
                let value = dot((0..geometry.queries).map(|query| {
                    (
                        score_gradients[query][key],
                        self.matrix(0, (batch, query, depth)).mul(qroot).f32(),
                    )
                }))
                .mul(root)
                .f32();
                contributions[1][geometry.index(1, (batch, key, depth))].push(value);
            }

            for column in 0..geometry.values {
                let value = dot((0..geometry.queries).map(|query| {
                    (
                        probabilities[query][key],
                        Interval::point(f64::from(
                            seed[(batch * geometry.queries + query) * geometry.values + column],
                        )),
                    )
                }));
                contributions[2][geometry.index(2, (batch, key, column))].push(value);
            }
        }

        if self.words[1] == 2 {
            for query in 0..geometry.queries {
                for key in 0..geometry.keys {
                    contributions[3][geometry.mask((batch, query, key))]
                        .push(score_gradients[query][key]);
                }
            }
        }
    }
}
