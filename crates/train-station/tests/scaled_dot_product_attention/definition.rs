//! The definition of the call: the query's scale factor, the pairs the masks exclude, F64 scores,
//! the expected forward values and the softmax VJP the gradient tests compare against.
//!
//! A pair is excluded where a Boolean mask is false, where a float mask element is exactly `-Inf`,
//! and under the causal rule where the key is after the query. An excluded pair takes no part in
//! its row: no sum reads its key, its value or its score. Every other pair follows IEEE
//! arithmetic, a float mask element added to its score.
use super::{Call, Expected, MaskValues, ravel, score_bound, unravel, weights};

impl Call {
    /// The scale as the one F32 factor the query is multiplied by; the key is read as is.
    fn factor(&self, depth: usize) -> f32 {
        self.options
            .scale()
            .unwrap_or_else(|| 1.0 / (depth as f64).sqrt()) as f32
    }

    /// What the masks add to the score at the broadcast `(coordinates, query, key)`: `None` for
    /// a pair they exclude.
    fn mask_term(&self, coordinates: &[usize], (query, key): (usize, usize)) -> Option<f64> {
        if self.options.causal() && key > query {
            return None;
        }

        let mut full = coordinates.to_vec();
        full.extend([query, key]);

        let Some((shape, values)) = &self.mask else {
            return Some(0.0);
        };

        let index = ravel(&full, shape);

        match values {
            MaskValues::Bool(values) => values[index].then_some(0.0),
            MaskValues::Float(values) => {
                (values[index] != f32::NEG_INFINITY).then(|| f64::from(values[index]))
            }
        }
    }

    /// The scores of one query row, in F64 from the F32 scaled query and the key: `None` for a
    /// pair that takes no part.
    fn scores(&self, coordinates: &[usize], query: usize) -> Vec<Option<f64>> {
        let geometry = self.geometry();
        let factor = self.factor(geometry.depth);
        let query_base = self.query.base(coordinates) + query * geometry.depth;
        let key_base = self.key.base(coordinates);
        (0..geometry.keys)
            .map(|key| {
                let term = self.mask_term(coordinates, (query, key))?;
                let dot: f64 = (0..geometry.depth)
                    .map(|dimension| {
                        let scaled_query = self.query.values[query_base + dimension] * factor;
                        let key = self.key.values[key_base + key * geometry.depth + dimension];
                        f64::from(scaled_query) * f64::from(key)
                    })
                    .sum();
                Some(dot + term)
            })
            .collect()
    }

    /// The expected output with the magnitude each element is judged by.
    pub(super) fn expected(&self) -> Vec<Expected> {
        if self.is_empty() {
            return self.expected_empty();
        }

        let geometry = self.geometry();
        let batches: usize = geometry.prefix.iter().product();
        let mut expected = Vec::new();
        for batch in 0..batches {
            let coordinates = unravel(batch, &geometry.prefix);
            let value_base = self.value.base(&coordinates);
            for query in 0..geometry.queries {
                let scores = self.scores(&coordinates, query);
                let weights = weights(&scores);
                let bound = score_bound(&scores);
                for column in 0..geometry.values {
                    let terms = (0..geometry.keys).filter_map(|key| {
                        let value = self.value.values[value_base + key * geometry.values + column];
                        Some(weights[key]? * f64::from(value))
                    });
                    let sum: f64 = terms.clone().sum();
                    let magnitude: f64 = terms.map(f64::abs).sum();
                    expected.push(Expected {
                        value: sum as f32,
                        scale: magnitude * (1.0 + bound),
                    });
                }
            }
        }

        expected
    }

    /// An empty boundary call is zero, or NaN when any operand sums to a nonfinite value.
    fn expected_empty(&self) -> Vec<Expected> {
        let poisoned = [&self.query, &self.key, &self.value]
            .iter()
            .any(|operand| operand.values.iter().sum::<f32>() * 0.0 != 0.0);
        let count: usize = self.output_shape().iter().product();
        let value = if poisoned { f32::NAN } else { 0.0 };

        vec![Expected { value, scale: 0.0 }; count]
    }

    /// The gradients of the output for `seed`, for the query, key, value and float mask, each
    /// with its magnitude; the mask entry is `None` without a float mask.
    pub(super) fn gradients(&self, seed: &[f32]) -> Vec<Option<Vec<Expected>>> {
        let (signed, bound) = self.accumulate(seed, false);
        let (absolute, _) = self.accumulate(seed, true);

        signed
            .into_iter()
            .zip(absolute)
            .map(|(signed, absolute)| {
                Some(
                    signed
                        .into_iter()
                        .zip(absolute)
                        .map(|(value, magnitude)| Expected {
                            value: value as f32,
                            scale: magnitude * (1.0 + bound),
                        })
                        .collect(),
                )
            })
            .chain((!self.float_mask()).then_some(None))
            .collect()
    }

    pub(super) fn float_mask(&self) -> bool {
        matches!(self.mask, Some((_, MaskValues::Float(_))))
    }

    /// Accumulated gradients of the query, key, value and (float) mask, and the largest finite
    /// score magnitude. `absolute` accumulates the magnitudes of every term instead, which is
    /// the scale the signed sums are judged by.
    fn accumulate(&self, seed: &[f32], absolute: bool) -> (Vec<Vec<f64>>, f64) {
        let geometry = self.geometry();
        let read = |value: f32| f64::from(if absolute { value.abs() } else { value });
        let factor = f64::from(self.factor(geometry.depth));
        let scale = if absolute { factor.abs() } else { factor };

        let mut gradients = vec![
            vec![0.0; self.query.values.len()],
            vec![0.0; self.key.values.len()],
            vec![0.0; self.value.values.len()],
        ];

        if let Some((shape, _)) = self.mask.as_ref().filter(|_| self.float_mask()) {
            gradients.push(vec![0.0; shape.iter().product()]);
        }

        let mut bound = 0.0f64;
        let batches: usize = geometry.prefix.iter().product();
        for batch in 0..batches {
            let coordinates = unravel(batch, &geometry.prefix);
            let (query_base, key_base, value_base) = (
                self.query.base(&coordinates),
                self.key.base(&coordinates),
                self.value.base(&coordinates),
            );

            for query in 0..geometry.queries {
                let scores = self.scores(&coordinates, query);
                bound = bound.max(score_bound(&scores));
                let weights = weights(&scores);
                let first = (batch * geometry.queries + query) * geometry.values;
                let row_seed = &seed[first..first + geometry.values];

                let upstream: Vec<f64> = (0..geometry.keys)
                    .map(|key| {
                        (0..geometry.values)
                            .map(|column| {
                                read(row_seed[column])
                                    * read(
                                        self.value.values
                                            [value_base + key * geometry.values + column],
                                    )
                            })
                            .sum()
                    })
                    .collect();

                let delta: f64 = weights
                    .iter()
                    .zip(&upstream)
                    .filter_map(|(weight, upstream_value)| Some((*weight)? * upstream_value))
                    .sum();

                for key in 0..geometry.keys {
                    // A pair that takes no part gives and receives nothing.
                    let Some(weight) = weights[key] else {
                        continue;
                    };
                    let difference = if absolute {
                        upstream[key] + delta
                    } else {
                        upstream[key] - delta
                    };
                    let score_gradient = weight * difference;
                    for dimension in 0..geometry.depth {
                        let query_slot = query_base + query * geometry.depth + dimension;
                        let key_slot = key_base + key * geometry.depth + dimension;
                        gradients[0][query_slot] +=
                            scale * score_gradient * read(self.key.values[key_slot]);
                        gradients[1][key_slot] +=
                            scale * score_gradient * read(self.query.values[query_slot]);
                    }

                    for column in 0..geometry.values {
                        gradients[2][value_base + key * geometry.values + column] +=
                            weight * read(row_seed[column]);
                    }

                    if let Some((shape, _)) = self.mask.as_ref().filter(|_| self.float_mask()) {
                        let full = [&coordinates[..], &[query, key]].concat();
                        gradients[3][ravel(&full, shape)] += score_gradient;
                    }
                }
            }
        }

        (gradients, bound)
    }
}
