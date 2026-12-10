//! Independent full-row mathematical attention oracle, bounded to validation fixtures.
use crate::contract::AttentionWords;
use crate::correctness::oracle::ddouble::{DoubleDouble, sum_dd};
use crate::correctness::oracle::eval::OracleValues;
use crate::correctness::oracle::eval_broadcast::{broadcast_shape, ravel, unravel};
use crate::correctness::oracle::types::SignedZeroRule;

pub(crate) fn output_shape(shapes: &[Vec<usize>]) -> Vec<usize> {
    let query = &shapes[0];
    let value = &shapes[2];
    if value.iter().product::<usize>() == 0 || query[query.len() - 2] == 0 {
        let mut output = query.clone();
        *output.last_mut().expect("matrix") = value[value.len() - 1];
        return output;
    }

    let mut prefix = broadcast_shape(
        &shapes[..3]
            .iter()
            .map(|shape| shape[..shape.len() - 2].to_vec())
            .collect::<Vec<_>>(),
    );
    prefix.extend([query[query.len() - 2], value[value.len() - 1]]);
    prefix
}

pub(super) struct Geometry<'a> {
    pub shapes: &'a [Vec<usize>],
    pub prefix: Vec<usize>,
    pub batches: usize,
    pub queries: usize,
    pub keys: usize,
    pub depth: usize,
    pub values: usize,
    head_groups: [usize; 3],
}

impl<'a> Geometry<'a> {
    pub(super) fn new(shapes: &'a [Vec<usize>], grouped: bool) -> Option<Self> {
        if shapes.len() < 3
            || shapes[..3]
                .iter()
                .any(|shape| shape.len() < if grouped { 3 } else { 2 })
        {
            return None;
        }

        let prefix = broadcast_shape(
            &shapes[..3]
                .iter()
                .map(|shape| shape[..shape.len() - 2].to_vec())
                .collect::<Vec<_>>(),
        );
        let last = |slot: usize, offset: usize| shapes[slot][shapes[slot].len() - offset];

        let head_groups = if grouped {
            [
                1,
                last(0, 3).checked_div(last(1, 3))?,
                last(0, 3).checked_div(last(2, 3))?,
            ]
        } else {
            [1; 3]
        };

        Some(Self {
            shapes,
            batches: prefix.iter().product(),
            prefix,
            queries: last(0, 2),
            keys: last(1, 2),
            depth: last(0, 1),
            values: last(2, 1),
            head_groups,
        })
    }

    pub(super) fn index(&self, slot: usize, (batch, row, column): (usize, usize, usize)) -> usize {
        let shape = &self.shapes[slot];
        let rank = shape.len();

        let mut coordinates = unravel(batch, &self.prefix);
        if let Some(head) = coordinates.last_mut() {
            *head /= self.head_groups[slot];
        }

        let base = ravel(&coordinates, &shape[..rank - 2], &self.prefix);
        (base * shape[rank - 2] + row) * shape[rank - 1] + column
    }

    pub(super) fn mask(&self, (batch, query, key): (usize, usize, usize)) -> usize {
        let mut coordinates = unravel(batch, &self.prefix);
        coordinates.extend([query, key]);
        let mut output = self.prefix.clone();
        output.extend([self.queries, self.keys]);

        ravel(&coordinates, &self.shapes[3], &output)
    }
}

pub(super) fn empty(shapes: &[Vec<usize>]) -> bool {
    shapes[2].iter().product::<usize>() == 0 || shapes[0][shapes[0].len() - 2] == 0
}

/// Inputs, geometry, mask mode, causal flag and scale of one full-row attention case.
struct Case<'a> {
    inputs: &'a [Vec<f64>],
    geometry: Geometry<'a>,
    words: [u64; 3],
    scale: f64,
}

fn evaluate(
    (inputs, shapes): (&[Vec<f64>], &[Vec<usize>]),
    attributes: &[u8],
    seed: Option<&[f64]>,
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let words = AttentionWords::decode(attributes).ok()?.0;
    let mut gradients: Vec<_> = inputs.iter().map(|input| vec![0.0; input.len()]).collect();

    if empty(shapes) {
        let total = inputs[..3]
            .iter()
            .map(|input| sum_dd(input).value())
            .sum::<f64>();
        let count = output_shape(shapes).iter().product();
        let output = vec![total * 0.0; count];

        if let Some(seed) = seed {
            let value = sum_dd(seed).value() * 0.0;
            for gradient in &mut gradients[..3] {
                gradient.fill(value);
            }
        }

        return Some((output, gradients));
    }

    let geometry = Geometry::new(shapes, words[0] & 4 != 0)?;
    let scale = if geometry.depth == 0 {
        0.0
    } else if words[0] & 2 != 0 {
        f64::from_bits(words[2])
    } else {
        1.0 / (geometry.depth as f64).sqrt()
    };

    let case = Case {
        inputs,
        geometry,
        words,
        scale,
    };

    let geometry = &case.geometry;
    let mut output = vec![0.0; geometry.batches * geometry.queries * geometry.values];

    for batch in 0..geometry.batches {
        for query in 0..geometry.queries {
            let probabilities = softmax(&case.logits(batch, query));
            case.write_output(&mut output, (batch, query), &probabilities);
            if let Some(seed) = seed {
                case.accumulate_gradients(&mut gradients, seed, (batch, query), &probabilities);
            }
        }
    }

    Some((output, gradients))
}

/// Max-shifted probabilities of one logit row; zero when every logit is masked.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponentials: Vec<_> = logits
        .iter()
        .map(|value| {
            if maximum == f64::NEG_INFINITY {
                0.0
            } else {
                (value - maximum).exp()
            }
        })
        .collect();

    let total = sum_dd(&exponentials).value();
    exponentials
        .iter()
        .map(|value| {
            if maximum == f64::NEG_INFINITY {
                0.0
            } else {
                value / total
            }
        })
        .collect()
}

impl Case<'_> {
    /// Scaled, masked and causal-masked scores of one query row.
    fn logits(&self, batch: usize, query: usize) -> Vec<f64> {
        let (geometry, words, inputs) = (&self.geometry, self.words, self.inputs);
        (0..geometry.keys)
            .map(|key| {
                let mut dot = DoubleDouble::zero();

                for depth in 0..geometry.depth {
                    dot = dot.add_product(
                        inputs[0][geometry.index(0, (batch, query, depth))],
                        inputs[1][geometry.index(1, (batch, key, depth))],
                    );
                }

                let score = if geometry.depth == 0 {
                    0.0
                } else {
                    dot.value() * self.scale
                };

                let mask = if words[1] == 1 {
                    if inputs[3][geometry.mask((batch, query, key))] == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    }
                } else if words[1] == 2 {
                    inputs[3][geometry.mask((batch, query, key))]
                } else {
                    0.0
                };

                score
                    + mask
                    + if words[0] & 1 != 0 && key > query {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    }
            })
            .collect()
    }

    /// Probability-weighted values of one query row into `output`.
    fn write_output(
        &self,
        output: &mut [f64],
        (batch, query): (usize, usize),
        probabilities: &[f64],
    ) {
        let geometry = &self.geometry;

        for column in 0..geometry.values {
            let mut sum = DoubleDouble::zero();

            for (key, &probability) in probabilities.iter().enumerate() {
                sum = sum.add_product(
                    probability,
                    self.inputs[2][geometry.index(2, (batch, key, column))],
                );
            }

            output[(batch * geometry.queries + query) * geometry.values + column] = sum.value();
        }
    }

    /// Adds the VJP contribution of one query row to the four input gradients.
    fn accumulate_gradients(
        &self,
        gradients: &mut [Vec<f64>],
        seed: &[f64],
        (batch, query): (usize, usize),
        probabilities: &[f64],
    ) {
        let (geometry, inputs) = (&self.geometry, self.inputs);
        let scale = self.scale;

        let upstream: Vec<_> = (0..geometry.keys)
            .map(|key| {
                let mut sum = DoubleDouble::zero();
                for column in 0..geometry.values {
                    sum = sum.add_product(
                        seed[(batch * geometry.queries + query) * geometry.values + column],
                        inputs[2][geometry.index(2, (batch, key, column))],
                    );
                }

                sum.value()
            })
            .collect();

        let products: Vec<_> = probabilities
            .iter()
            .zip(&upstream)
            .map(|(probability, upstream)| probability * upstream)
            .collect();
        let delta = sum_dd(&products).value();

        for key in 0..geometry.keys {
            let score_gradient = probabilities[key] * (upstream[key] - delta);

            for depth in 0..geometry.depth {
                gradients[0][geometry.index(0, (batch, query, depth))] +=
                    scale * score_gradient * inputs[1][geometry.index(1, (batch, key, depth))];
                gradients[1][geometry.index(1, (batch, key, depth))] +=
                    scale * score_gradient * inputs[0][geometry.index(0, (batch, query, depth))];
            }

            for column in 0..geometry.values {
                gradients[2][geometry.index(2, (batch, key, column))] += probabilities[key]
                    * seed[(batch * geometry.queries + query) * geometry.values + column];
            }

            if self.words[1] == 2 {
                gradients[3][geometry.mask((batch, query, key))] += score_gradient;
            }
        }
    }
}

pub(super) fn forward(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let values = evaluate((inputs, shapes), attributes, None)?.0;

    Some(OracleValues {
        uncertainty: vec![0.0; values.len()],
        values,
        abs_sums: vec![],
        depths: vec![],
        exactness: "independent_full_row_double_double_attention_point",
        signed_zeros: SignedZeroRule::Ignore,
        bool_bytes: None,
    })
}

pub(super) fn vjp(
    (inputs, shapes): (&[Vec<f64>], &[Vec<usize>]),
    attributes: &[u8],
    seed: &[f64],
) -> Option<Vec<Vec<f64>>> {
    evaluate((inputs, shapes), attributes, Some(seed)).map(|result| result.1)
}

#[cfg(test)]
mod tests;
