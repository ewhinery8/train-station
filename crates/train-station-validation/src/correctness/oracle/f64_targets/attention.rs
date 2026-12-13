//! Independent full-row attention identities with outward arithmetic enclosures.

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::contract::AttentionWords;
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_vjp::SlotTargets;
use crate::correctness::oracle::training_attention::{Geometry, empty, output_shape};
use crate::correctness::oracle::training_interval::Interval;

mod grouped;

pub(crate) struct Evaluation {
    output: Vec<Interval>,
    gradients: Vec<Vec<Interval>>,
}

impl Evaluation {
    pub(crate) fn stored_gradients(mut self, fixture: &crate::Fixture, brain: bool) -> Self {
        crate::correctness::oracle::half_storage::gradients(fixture, &mut self.gradients, brain);
        self
    }

    pub(crate) fn midpoints(&self) -> (Vec<f64>, Vec<Vec<f64>>) {
        let midpoint = |value: &Interval| {
            if value.lo == value.hi || value.lo.is_nan() {
                value.lo
            } else {
                value.lo * 0.5 + value.hi * 0.5
            }
        };
        (
            self.output.iter().map(midpoint).collect(),
            self.gradients
                .iter()
                .map(|slot| slot.iter().map(midpoint).collect())
                .collect(),
        )
    }

    pub(crate) fn accepts_half(&self, bytes: &[u8], slot: Option<usize>, brain: bool) -> bool {
        let targets = slot.map_or(self.output.as_slice(), |slot| &self.gradients[slot]);
        bytes.len() == targets.len() * 2
            && bytes
                .as_chunks::<2>()
                .0
                .iter()
                .zip(targets)
                .all(|(bytes, target)| {
                    let bits = u16::from_le_bytes(*bytes);
                    let value = crate::correctness::dtype_half::decode(bits, brain);
                    if target.lo.is_nan() && target.hi.is_nan() {
                        return value.is_nan();
                    }
                    let lower = crate::correctness::dtype_half::encode(target.lo, brain);
                    let upper = crate::correctness::dtype_half::encode(target.hi, brain);
                    if lower == upper {
                        return bits == lower;
                    }
                    target.lo.is_finite()
                        && target.hi.is_finite()
                        && value >= crate::correctness::dtype_half::decode(lower, brain)
                        && value <= crate::correctness::dtype_half::decode(upper, brain)
                })
    }
}

fn round(value: Interval, half: bool) -> Interval {
    if half { value.f32() } else { value }
}

/// Absolute-product gamma bound covers any unfused contraction order, including cancellation.
fn dot(terms: impl Iterator<Item = (Interval, Interval)>, half: bool) -> Interval {
    let products: Vec<_> = terms.map(|(left, right)| left.mul(right)).collect();

    if products.is_empty() {
        return Interval::point(0.0);
    }

    let mut sum = Interval::point(0.0);
    let mut magnitude = 0.0;

    for &product in &products {
        sum = sum.add(product);
        magnitude = (magnitude + product.lo.abs().max(product.hi.abs())).next_up();
    }

    if sum.lo.is_nan() || sum.hi.is_nan() || !magnitude.is_finite() {
        return round(sum, half);
    }

    let unit = if half {
        2.0f64.powi(-24)
    } else {
        2.0f64.powi(-53)
    };
    let depth = (2 * products.len() + 1) as f64;
    let radius = (depth * unit / (1.0 - depth * unit) * magnitude).next_up();

    round(
        Interval {
            lo: (sum.lo - radius).next_down(),
            hi: (sum.hi + radius).next_up(),
        },
        half,
    )
}

fn exponential(value: Interval, half: bool) -> Interval {
    if half {
        return value.exp();
    }
    if value.lo.is_nan() || value.hi.is_nan() {
        return Interval::point(f64::NAN);
    }
    if value.lo == f64::NEG_INFINITY && value.hi == f64::NEG_INFINITY {
        return Interval::point(0.0);
    }

    let endpoint = |value: f64| {
        if value == f64::NEG_INFINITY || value < -745.0 {
            return 0.0;
        }
        super::logsumexp::exponential(DoubleDouble::from_f64(value)).value()
    };

    let (lower, upper) = (endpoint(value.lo), endpoint(value.hi));

    // Degree-24 DD exponential uncertainty and library rounding are enclosed separately
    // from propagated score uncertainty; retain gradual underflow at the -745 cutoff.
    let error = gamma_f64(64).expect("fixed depth") * upper.abs() + 64.0 * f64::from_bits(1);

    Interval {
        lo: (lower - error).next_down().max(0.0),
        hi: (upper + error).next_up(),
    }
}

pub(crate) fn evaluate(
    operands: &[WideOperand],
    (attributes, seed): (&[u8], Option<&[f64]>),
    half: bool,
) -> Option<Evaluation> {
    let words = AttentionWords::decode(attributes).ok()?.0;

    if words[0] & 4 != 0 {
        return grouped::evaluate(operands, (attributes, seed), half);
    }

    let shapes: Vec<_> = operands
        .iter()
        .map(|operand| operand.shape.clone())
        .collect();
    let geometry = Geometry::new(&shapes, false)?;
    let count: usize = output_shape(&shapes).iter().product();

    if seed.is_some_and(|seed| seed.len() != count) {
        return None;
    }

    let mut result = Evaluation {
        output: vec![Interval::point(0.0); count],
        gradients: operands
            .iter()
            .map(|operand| vec![Interval::point(0.0); operand.values.len()])
            .collect(),
    };
    let rounded = |value| round(value, half);

    if empty(&shapes) {
        return Some(empty_result(result, (operands, seed), half));
    }

    let scale = if words[0] & 2 != 0 {
        Interval::point(f64::from_bits(words[2]))
    } else {
        Interval::point(1.0).div(Interval::point(geometry.depth as f64).sqrt())
    };
    let negative = scale.hi < 0.0;
    let magnitude = if negative {
        Interval::point(0.0).sub(scale)
    } else {
        scale
    };
    let root = rounded(magnitude.sqrt());
    let query_root = if negative {
        rounded(Interval::point(0.0).sub(root))
    } else {
        root
    };

    let case = Case {
        operands,
        geometry,
        words,
        roots: (root, query_root),
        half,
    };
    let geometry = &case.geometry;
    let mut contributions: Vec<Vec<Vec<Interval>>> = operands
        .iter()
        .map(|operand| vec![Vec::new(); operand.values.len()])
        .collect();

    for batch in 0..geometry.batches {
        for query in 0..geometry.queries {
            let scores = case.scores((batch, query));
            let probabilities = probabilities(&scores, half);

            for column in 0..geometry.values {
                result.output[(batch * geometry.queries + query) * geometry.values + column] = dot(
                    probabilities.iter().enumerate().map(|(key, &probability)| {
                        (probability, case.matrix(2, (batch, key, column)))
                    }),
                    half,
                );
            }

            if let Some(seed) = seed {
                case.accumulate(((batch, query), &probabilities, seed), &mut contributions);
            }
        }
    }

    result.gradients = contributions
        .into_iter()
        .map(|slot| {
            slot.into_iter()
                .map(|terms| {
                    dot(
                        terms.into_iter().map(|term| (term, Interval::point(1.0))),
                        half,
                    )
                })
                .collect()
        })
        .collect();

    Some(result)
}

fn empty_result(
    mut result: Evaluation,
    (operands, seed): (&[WideOperand], Option<&[f64]>),
    half: bool,
) -> Evaluation {
    let rounded = |value| round(value, half);
    let total = operands[..3]
        .iter()
        .map(|operand| {
            dot(
                operand
                    .values
                    .iter()
                    .map(|&value| (Interval::point(value), Interval::point(1.0))),
                half,
            )
        })
        .fold(Interval::point(0.0), |left, right| rounded(left.add(right)));

    result.output.fill(rounded(total.mul(Interval::point(0.0))));

    if let Some(seed) = seed {
        let zero = dot(
            seed.iter()
                .map(|&value| (Interval::point(value), Interval::point(1.0))),
            half,
        )
        .mul(Interval::point(0.0));

        for slot in &mut result.gradients[..3] {
            slot.fill(rounded(zero));
        }
    }

    result
}

struct Case<'a> {
    operands: &'a [WideOperand],
    geometry: Geometry<'a>,
    words: [u64; 3],
    roots: (Interval, Interval),
    half: bool,
}

impl Case<'_> {
    #[inline]
    fn matrix(&self, slot: usize, coordinate: (usize, usize, usize)) -> Interval {
        Interval::point(self.operands[slot].values[self.geometry.index(slot, coordinate)])
    }

    fn scores(&self, (batch, query): (usize, usize)) -> Vec<Interval> {
        let (geometry, words, operands, half) =
            (&self.geometry, self.words, self.operands, self.half);
        let (root, query_root) = self.roots;
        let rounded = |value| round(value, half);
        let matrix = |slot, coordinate| self.matrix(slot, coordinate);

        (0..geometry.keys)
            .map(|key| {
                let score = dot(
                    (0..geometry.depth).map(|depth| {
                        (
                            rounded(matrix(0, (batch, query, depth)).mul(query_root)),
                            rounded(matrix(1, (batch, key, depth)).mul(root)),
                        )
                    }),
                    half,
                );

                if words[0] & 1 != 0 && key > query
                    || words[1] == 1
                        && operands[3].values[geometry.mask((batch, query, key))] == 0.0
                {
                    rounded(score.add(Interval::point(f64::NEG_INFINITY)))
                } else if words[1] == 2 {
                    rounded(score.add(Interval::point(
                        operands[3].values[geometry.mask((batch, query, key))],
                    )))
                } else {
                    score
                }
            })
            .collect()
    }

    fn accumulate(
        &self,
        ((batch, query), probabilities, seed): ((usize, usize), &[Interval], &[f64]),
        contributions: &mut [Vec<Vec<Interval>>],
    ) {
        let (geometry, words, half) = (&self.geometry, self.words, self.half);
        let (root, query_root) = self.roots;
        let rounded = |value| round(value, half);
        let matrix = |slot, coordinate| self.matrix(slot, coordinate);

        let upstream: Vec<_> = (0..geometry.keys)
            .map(|key| {
                dot(
                    (0..geometry.values).map(|column| {
                        (
                            Interval::point(
                                seed[(batch * geometry.queries + query) * geometry.values + column],
                            ),
                            matrix(2, (batch, key, column)),
                        )
                    }),
                    half,
                )
            })
            .collect();

        let delta = dot(
            probabilities.iter().copied().zip(upstream.iter().copied()),
            half,
        );
        let tangents: Vec<_> = probabilities
            .iter()
            .zip(&upstream)
            .map(|(&probability, &upstream)| rounded(probability.mul(rounded(upstream.sub(delta)))))
            .collect();

        for depth in 0..geometry.depth {
            let gradient = dot(
                tangents.iter().enumerate().map(|(key, &tangent)| {
                    (tangent, rounded(matrix(1, (batch, key, depth)).mul(root)))
                }),
                half,
            );

            contributions[0][geometry.index(0, (batch, query, depth))]
                .push(rounded(gradient.mul(query_root)));
        }

        for key in 0..geometry.keys {
            for depth in 0..geometry.depth {
                contributions[1][geometry.index(1, (batch, key, depth))].push(rounded(
                    rounded(
                        tangents[key]
                            .mul(rounded(matrix(0, (batch, query, depth)).mul(query_root))),
                    )
                    .mul(root),
                ));
            }

            for column in 0..geometry.values {
                contributions[2][geometry.index(2, (batch, key, column))].push(rounded(
                    probabilities[key].mul(Interval::point(
                        seed[(batch * geometry.queries + query) * geometry.values + column],
                    )),
                ));
            }

            if words[1] == 2 {
                contributions[3][geometry.mask((batch, query, key))].push(tangents[key]);
            }
        }
    }
}

fn probabilities(scores: &[Interval], half: bool) -> Vec<Interval> {
    if scores
        .iter()
        .all(|score| score.lo == f64::NEG_INFINITY && score.hi == f64::NEG_INFINITY)
    {
        return vec![Interval::point(0.0); scores.len()];
    }
    if scores
        .iter()
        .any(|score| score.lo.is_nan() || score.hi.is_nan())
    {
        return vec![Interval::point(f64::NAN); scores.len()];
    }

    let maximum = Interval {
        lo: scores
            .iter()
            .map(|score| score.lo)
            .fold(f64::NEG_INFINITY, f64::max),
        hi: scores
            .iter()
            .map(|score| score.hi)
            .fold(f64::NEG_INFINITY, f64::max),
    };
    let exponentials: Vec<_> = scores
        .iter()
        .map(|&score| exponential(round(score.sub(maximum), half), half))
        .collect();
    let total = dot(
        exponentials
            .iter()
            .map(|&value| (value, Interval::point(1.0))),
        half,
    );

    exponentials
        .into_iter()
        .map(|value| round(value.div(total), half))
        .collect()
}

fn target(value: Interval) -> Option<Target> {
    if value.lo == 0.0 && value.hi == 0.0 && value.lo.to_bits() != value.hi.to_bits() {
        return Some(Target::Bounded {
            exact: DoubleDouble::zero(),
            abs_sum: f64::MIN_POSITIVE,
            depth: 1,
            f32_depth: 0,
        });
    }
    if value.lo == value.hi || value.lo.is_nan() && value.hi.is_nan() {
        return Some(non_finite(value.lo).map_or(Target::Bits(value.lo.to_bits()), Target::Class));
    }
    if !value.lo.is_finite() || !value.hi.is_finite() {
        return None;
    }

    let midpoint = value.lo * 0.5 + value.hi * 0.5;
    let radius = (midpoint - value.lo).max(value.hi - midpoint).next_up();

    Some(Target::Bounded {
        exact: DoubleDouble::from_f64(midpoint),
        abs_sum: (radius / gamma_f64(1)?).next_up(),
        depth: 1,
        f32_depth: 0,
    })
}

pub(super) fn forward(operands: &[WideOperand], attributes: &[u8]) -> Option<ForwardTargets> {
    Some(ForwardTargets {
        targets: evaluate(operands, (attributes, None), false)?
            .output
            .into_iter()
            .map(target)
            .collect::<Option<_>>()?,
        narrow: false,
    })
}

pub(in crate::correctness::oracle) fn vjp(
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    evaluate(operands, (attributes, Some(seed)), false)?
        .gradients
        .into_iter()
        .map(|slot| {
            Some(SlotTargets {
                targets: slot.into_iter().map(target).collect::<Option<_>>()?,
                narrow: false,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
