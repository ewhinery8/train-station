//! Independent rounded interval AD of Matmul→Scale→Add→Softmax→Matmul.
//! The finite timing control uses rank2 Q/K/V, noncausal none/F32 mask, and
//! nonempty dimensions. This is the ordinary full-score primitive graph, not
//! the fused packed-prescale/online-O implementation or its saved statistics.
use crate::contract::AttentionWords;
use crate::correctness::oracle::score::ScoredCase;
use crate::correctness::oracle::training_attention::Geometry;
use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::{Interval, sum_f32, tree};
use crate::correctness::oracle::training_primitive_bounds::dot;

#[derive(Clone)]
struct Normalizer {
    maximum: Interval,
    sum: Interval,
}

fn maximum(values: &[Interval]) -> Interval {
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

impl Normalizer {
    fn combine(left: Self, right: Self) -> Self {
        let maximum = maximum(&[left.maximum, right.maximum]);
        let scale = |value: Interval| value.sub(maximum).f32().exp();

        let sum = left
            .sum
            .mul(scale(left.maximum))
            .f32()
            .add(right.sum.mul(scale(right.maximum)).f32())
            .f32();

        Self { maximum, sum }
    }
}

fn probabilities(scores: &[Interval]) -> Vec<Interval> {
    let leaves: Vec<_> = scores
        .chunks(1024)
        .map(|leaf| {
            let maximum = maximum(leaf);
            let terms: Vec<_> = leaf
                .iter()
                .map(|&value| value.sub(maximum).f32().exp())
                .collect();
            Normalizer {
                maximum,
                sum: sum_f32(&terms),
            }
        })
        .collect();

    let total = tree(
        &leaves,
        Normalizer {
            maximum: Interval::point(f64::NEG_INFINITY),
            sum: Interval::point(0.0),
        },
        Normalizer::combine,
    );

    scores
        .iter()
        .map(|&value| value.sub(total.maximum).f32().exp().div(total.sum).f32())
        .collect()
}

/// Inputs, geometry and fixed scale of one finite full-score attention graph.
struct Graph<'a> {
    inputs: &'a [Vec<f32>],
    geometry: Geometry<'a>,
    masked: bool,
    scale: Interval,
}

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    let (_, inputs, shapes, attributes) = case;
    let words = AttentionWords::decode(attributes).ok()?.0;

    if shapes.len() < 3
        || shapes[..3].iter().any(|shape| shape.len() != 2)
        || words[0] & !2 != 0
        || !matches!(words[1], 0 | 2)
        || inputs.iter().flatten().any(|value| !value.is_finite())
        || seed.is_some_and(|seed| seed.iter().any(|value| !value.is_finite()))
    {
        return None;
    }

    let geometry = Geometry::new(shapes, false)?;
    if geometry.queries == 0 || geometry.keys == 0 || geometry.depth == 0 || geometry.values == 0 {
        return None;
    }

    let scale = if words[0] & 2 != 0 {
        Interval::point(f64::from_bits(words[2]))
    } else {
        Interval::point(1.0).div(Interval::point(geometry.depth as f64).sqrt())
    };

    if !scale.lo.is_finite()
        || !scale.hi.is_finite()
        || !(scale.lo as f32).is_finite()
        || !(scale.hi as f32).is_finite()
    {
        return None;
    }

    let graph = Graph {
        inputs,
        geometry,
        masked: words[1] == 2,
        scale: scale.f32(),
    };

    let probability = graph.probability_rows()?;
    let output = graph.output(&probability);

    let mut gradients = Vec::new();
    if let Some(seed) = seed {
        if seed.len() != output.len() {
            return None;
        }
        gradients = graph.gradients(&probability, seed);
    }

    Some(Bounds { output, gradients })
}

impl Graph<'_> {
    fn matrix(&self, slot: usize, row: usize, column: usize) -> Interval {
        Interval::point(f64::from(
            self.inputs[slot][self.geometry.index(slot, (0, row, column))],
        ))
    }

    /// Softmax probabilities of every query row; `None` when a score is not finite.
    fn probability_rows(&self) -> Option<Vec<Vec<Interval>>> {
        let (queries, keys, depth) = (
            self.geometry.queries,
            self.geometry.keys,
            self.geometry.depth,
        );
        let mut probability = Vec::with_capacity(queries);

        for query in 0..queries {
            let scores: Vec<_> = (0..keys)
                .map(|key| {
                    let raw = dot((0..depth).map(|column| {
                        (self.matrix(0, query, column), self.matrix(1, key, column))
                    }));
                    let score = raw.mul(self.scale).f32();
                    if self.masked {
                        score
                            .add(Interval::point(f64::from(
                                self.inputs[3][self.geometry.mask((0, query, key))],
                            )))
                            .f32()
                    } else {
                        score
                    }
                })
                .collect();

            // The frozen ordinary comparator requires finite score intermediates;
            // overflow/singular extensions are unproved and remain inconclusive.
            if scores
                .iter()
                .any(|value| !value.lo.is_finite() || !value.hi.is_finite())
            {
                return None;
            }

            probability.push(probabilities(&scores));
        }

        Some(probability)
    }

    /// Probability-weighted values, one row per query.
    fn output(&self, probability: &[Vec<Interval>]) -> Vec<Interval> {
        let (queries, keys, values) = (
            self.geometry.queries,
            self.geometry.keys,
            self.geometry.values,
        );
        let mut output = Vec::with_capacity(queries * values);

        for row in probability {
            for column in 0..values {
                output.push(dot(
                    (0..keys).map(|key| (row[key], self.matrix(2, key, column)))
                ));
            }
        }

        output
    }

    /// Gradients of the query, key, value and (when present) mask inputs for `seed`.
    fn gradients(&self, probability: &[Vec<Interval>], seed: &[f32]) -> Vec<Vec<Interval>> {
        let (queries, keys, depth, values) = (
            self.geometry.queries,
            self.geometry.keys,
            self.geometry.depth,
            self.geometry.values,
        );

        let mut gradients: Vec<_> = self
            .inputs
            .iter()
            .map(|input| vec![Interval::point(0.0); input.len()])
            .collect();

        let upstream =
            |row: usize, column: usize| Interval::point(f64::from(seed[row * values + column]));
        let (score_cotangents, mask_terms) = self.score_cotangents(probability, seed);

        for query in 0..queries {
            for column in 0..depth {
                gradients[0][query * depth + column] = dot((0..keys)
                    .map(|key| (score_cotangents[query][key], self.matrix(1, key, column))));
            }
        }

        for key in 0..keys {
            for column in 0..depth {
                gradients[1][key * depth + column] = dot((0..queries)
                    .map(|query| (self.matrix(0, query, column), score_cotangents[query][key])));
            }

            for column in 0..values {
                gradients[2][key * values + column] =
                    dot((0..queries)
                        .map(|query| (probability[query][key], upstream(query, column))));
            }
        }

        if self.masked {
            for (index, terms) in mask_terms.iter().enumerate() {
                gradients[3][index] = if terms.len() == 1 {
                    terms[0]
                } else {
                    sum_f32(terms)
                };
            }
        }

        gradients
    }

    /// Scaled score cotangents per query row and the per-mask-slot softmax terms.
    fn score_cotangents(
        &self,
        probability: &[Vec<Interval>],
        seed: &[f32],
    ) -> (Vec<Vec<Interval>>, Vec<Vec<Interval>>) {
        let (queries, keys, values) = (
            self.geometry.queries,
            self.geometry.keys,
            self.geometry.values,
        );

        let upstream =
            |row: usize, column: usize| Interval::point(f64::from(seed[row * values + column]));
        let mut score_cotangents = Vec::with_capacity(queries);
        let mut mask_terms: Vec<Vec<Interval>> = if self.masked {
            vec![Vec::new(); self.inputs[3].len()]
        } else {
            Vec::new()
        };

        for query in 0..queries {
            let probability_cotangents: Vec<_> = (0..keys)
                .map(|key| {
                    dot((0..values)
                        .map(|column| (upstream(query, column), self.matrix(2, key, column))))
                })
                .collect();

            let products: Vec<_> = probability[query]
                .iter()
                .zip(&probability_cotangents)
                .map(|(&probability, &cotangent)| probability.mul(cotangent).f32())
                .collect();
            let delta = sum_f32(&products);

            let mut row = Vec::with_capacity(keys);
            for key in 0..keys {
                let softmax = probability[query][key]
                    .mul(probability_cotangents[key].sub(delta).f32())
                    .f32();
                if self.masked {
                    mask_terms[self.geometry.mask((0, query, key))].push(softmax);
                }
                row.push(softmax.mul(self.scale).f32());
            }

            score_cotangents.push(row);
        }

        (score_cotangents, mask_terms)
    }
}
