//! Independent outward loss and seeded-gradient enclosures at accumulator precision.

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::contract::CrossEntropyWords;
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_vjp::SlotTargets;
use crate::correctness::oracle::training_interval::Interval;
use crate::correctness::oracle::training_statistics::{sum, sum_f32, tree};

pub(crate) mod staged_half;
pub(crate) mod staged_probability;

#[derive(Debug)]
pub(crate) struct Evaluation {
    output: Vec<Interval>,
    gradients: Vec<Vec<Interval>>,
}

impl Evaluation {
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

                    if target.lo != target.hi && (!target.lo.is_finite() || !target.hi.is_finite())
                    {
                        return false;
                    }

                    let lower = crate::correctness::dtype_half::encode(target.lo, brain);
                    let upper = crate::correctness::dtype_half::encode(target.hi, brain);

                    if lower == upper {
                        return bits == lower;
                    }

                    value >= crate::correctness::dtype_half::decode(lower, brain)
                        && value <= crate::correctness::dtype_half::decode(upper, brain)
                })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Precision {
    half: bool,
}

impl Precision {
    fn round(self, value: Interval) -> Interval {
        if self.half { value.f32() } else { value }
    }

    fn sum(self, values: &[Interval]) -> Interval {
        if self.half {
            sum_f32(values)
        } else {
            sum(values)
        }
    }

    fn exp(self, value: Interval) -> Interval {
        if self.half {
            value.exp()
        } else {
            value.exp_f64()
        }
    }

    fn log(self, value: Interval) -> Interval {
        if self.half {
            value.log()
        } else {
            value.log_f64()
        }
    }

    fn normalizer(self, values: &[f64]) -> (f64, Interval) {
        let block = if self.half { 1024 } else { 512 };
        let blocks: Vec<_> = values
            .chunks(block)
            .map(|values| {
                let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let terms: Vec<_> = values
                    .iter()
                    .map(|&value| {
                        self.exp(self.round(Interval::point(value).sub(Interval::point(maximum))))
                    })
                    .collect();
                (maximum, self.sum(&terms))
            })
            .collect();

        // The independently recursive tree has the declared block split; the empty
        // state never participates in a nonempty subtree.
        if self.half {
            tree(
                &blocks,
                (f64::NEG_INFINITY, Interval::point(0.0)),
                combine_half,
            )
        } else {
            tree(
                &blocks,
                (f64::NEG_INFINITY, Interval::point(0.0)),
                combine_wide,
            )
        }
    }
}

fn combine(left: (f64, Interval), right: (f64, Interval), precision: Precision) -> (f64, Interval) {
    let maximum = left.0.max(right.0);

    if maximum == f64::NEG_INFINITY {
        return (maximum, Interval::point(0.0));
    }

    let scale = |value| {
        precision.exp(precision.round(Interval::point(value).sub(Interval::point(maximum))))
    };

    (
        maximum,
        precision.round(
            precision
                .round(left.1.mul(scale(left.0)))
                .add(precision.round(right.1.mul(scale(right.0)))),
        ),
    )
}

fn combine_half(left: (f64, Interval), right: (f64, Interval)) -> (f64, Interval) {
    combine(left, right, Precision { half: true })
}

fn combine_wide(left: (f64, Interval), right: (f64, Interval)) -> (f64, Interval) {
    combine(left, right, Precision { half: false })
}

struct Loss {
    reduction: u64,
    valid: usize,
    smoothed: bool,
    alpha: Interval,
    beta: Interval,
    precision: Precision,
}

fn negative(value: Interval) -> Interval {
    Interval {
        lo: -value.hi,
        hi: -value.lo,
    }
}

impl Loss {
    fn average(&self, value: Interval) -> Interval {
        if self.reduction == 1 {
            self.precision
                .round(value.div(Interval::point(self.valid as f64)))
        } else {
            value
        }
    }

    fn combine(&self, nll: Interval, smooth: Interval) -> Interval {
        if self.smoothed {
            self.precision.round(
                self.precision
                    .round(self.alpha.mul(nll))
                    .add(self.precision.round(self.beta.mul(smooth))),
            )
        } else {
            nll
        }
    }

    fn gradient(
        &self,
        values: &[f64],
        target: usize,
        statistics: (f64, Interval),
        seed: f64,
    ) -> Vec<Interval> {
        let precision = self.precision;
        let round = |value| precision.round(value);
        let scale = self.average(Interval::point(seed));
        let nll = self.average(if self.smoothed {
            round(Interval::point(seed).mul(self.alpha))
        } else {
            Interval::point(seed)
        });
        let smooth = if self.smoothed {
            self.average(round(Interval::point(seed).mul(self.beta)))
        } else {
            Interval::point(0.0)
        };

        let contributions: Vec<_> = (0..values.len())
            .map(|class| {
                let value = if class == target {
                    negative(nll)
                } else {
                    Interval::point(0.0)
                };
                if self.smoothed {
                    round(value.sub(smooth))
                } else {
                    value
                }
            })
            .collect();

        let total = if values.len() == 1 {
            contributions[0]
        } else {
            precision.sum(&contributions)
        };
        let shift = precision.log(statistics.1);

        values
            .iter()
            .enumerate()
            .map(|(class, &value)| {
                let delta = round(Interval::point(value).sub(Interval::point(statistics.0)));
                let ordered = round(
                    contributions[class]
                        .sub(round(precision.exp(round(delta.sub(shift))).mul(total))),
                );

                if !seed.is_finite() || seed == 0.0 || scale.lo == 0.0 && scale.hi == 0.0 {
                    return ordered;
                }

                let probability = round(precision.exp(delta).div(statistics.1));
                let expected = if class == target {
                    round(self.alpha.add(self.beta))
                } else {
                    self.beta
                };
                let direct = round(round(probability.sub(expected)).mul(scale));

                // The candidate's signed-zero repair selects the source-order value only
                // at a zero direct result. Retain both possibilities at uncertain zeros.
                if direct.lo <= 0.0
                    && direct.hi >= 0.0
                    && ordered.lo.is_finite()
                    && ordered.hi.is_finite()
                {
                    Interval {
                        lo: direct.lo.min(ordered.lo),
                        hi: direct.hi.max(ordered.hi),
                    }
                } else {
                    direct
                }
            })
            .collect()
    }
}

pub(crate) fn evaluate(
    operands: &[WideOperand],
    (attributes, seed): (&[u8], Option<&[f64]>),
    half: bool,
) -> Option<Evaluation> {
    let shapes: Vec<_> = operands
        .iter()
        .map(|operand| operand.shape.clone())
        .collect();

    if crate::correctness::oracle::cross_entropy_forms::is_extended(&shapes, operands.len()) {
        return enclose_extended(operands, (attributes, seed, half));
    }

    let [source, targets] = operands else {
        return None;
    };
    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    let classes = *source.shape.get(usize::from(source.shape.len() > 1))?;
    let spatial = source.shape.iter().skip(2).product::<usize>();
    let rows = targets.values.len();

    if source.values.len() != rows * classes
        || words[0] > 2
        || seed.is_some_and(|seed| seed.len() != if words[0] == 0 { rows } else { 1 })
    {
        return None;
    }

    let precision = Precision { half };
    let smoothing = f64::from_bits(words[2]);
    let ignored = words[1] as i64;
    let smoothed = smoothing > 0.0;

    let loss = Loss {
        reduction: words[0],
        valid: targets
            .values
            .iter()
            .filter(|&&target| target as i64 != ignored)
            .count(),
        smoothed,
        alpha: precision.round(Interval::point(if smoothed {
            1.0 - smoothing
        } else {
            1.0
        })),
        beta: precision.round(Interval::point(if smoothed {
            smoothing / classes as f64
        } else {
            0.0
        })),
        precision,
    };

    let mut nll = vec![Interval::point(0.0); rows];
    let mut smooth = nll.clone();
    let mut gradient = vec![Interval::point(0.0); source.values.len()];

    for row in 0..rows {
        let index = |class| (row / spatial * classes + class) * spatial + row % spatial;
        let values: Vec<_> = (0..classes)
            .map(|class| source.values[index(class)])
            .collect();
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let normalizable = maximum.is_finite() && values.iter().all(|value| !value.is_nan());

        if targets.values[row] as i64 == ignored {
            if !normalizable {
                for class in 0..classes {
                    gradient[index(class)] = Interval::point(f64::NAN);
                }
            }
            continue;
        }

        let target = usize::try_from(targets.values[row] as i64).ok()?;

        if target >= classes {
            return None;
        }

        if !normalizable {
            nll[row] = Interval::point(f64::NAN);
            smooth[row] = nll[row];
            for class in 0..classes {
                gradient[index(class)] = nll[row];
            }
            continue;
        }

        let statistics = precision.normalizer(&values);
        let shift = precision.log(statistics.1);
        let logged: Vec<_> = values
            .iter()
            .map(|&value| {
                precision.round(
                    precision
                        .round(Interval::point(value).sub(Interval::point(statistics.0)))
                        .sub(shift),
                )
            })
            .collect();
        nll[row] = negative(logged[target]);

        if smoothed {
            smooth[row] = negative(precision.sum(&logged));
        }

        if let Some(seed) = seed {
            let seed = seed[if loss.reduction == 0 { row } else { 0 }];

            for (class, value) in loss
                .gradient(&values, target, statistics, seed)
                .into_iter()
                .enumerate()
            {
                gradient[index(class)] = value;
            }
        }
    }

    let output = if loss.reduction == 0 {
        nll.into_iter()
            .zip(smooth)
            .map(|(nll, smooth)| loss.combine(nll, smooth))
            .collect()
    } else {
        vec![loss.combine(
            loss.average(precision.sum(&nll)),
            loss.average(precision.sum(&smooth)),
        )]
    };

    Some(Evaluation {
        output,
        gradients: vec![gradient, vec![Interval::point(0.0); rows]],
    })
}

fn enclose_extended(
    operands: &[WideOperand],
    case: (&[u8], Option<&[f64]>, bool),
) -> Option<Evaluation> {
    let (attributes, seed, half) = case;
    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    let shapes: Vec<_> = operands
        .iter()
        .map(|operand| operand.shape.clone())
        .collect();
    let values: Vec<_> = operands
        .iter()
        .map(|operand| operand.values.clone())
        .collect();
    let point =
        crate::correctness::oracle::cross_entropy_forms::point(&values, &shapes, (words, seed))?;
    let widen = |value: f64| crate::correctness::oracle::cross_entropy_forms::widen(value, half);

    Some(Evaluation {
        output: point.output.into_iter().map(widen).collect(),
        gradients: point
            .gradients
            .into_iter()
            .map(|slot| slot.into_iter().map(widen).collect())
            .collect(),
    })
}

fn target(value: Interval) -> Option<Target> {
    if value.lo == value.hi || value.lo.is_nan() && value.hi.is_nan() {
        return Some(non_finite(value.lo).map_or(Target::Bits(value.lo.to_bits()), Target::Class));
    }
    if !value.lo.is_finite() || !value.hi.is_finite() {
        return None;
    }

    let midpoint = value.lo * 0.5 + value.hi * 0.5;
    let radius = (midpoint - value.lo).max(value.hi - midpoint).next_up();
    let abs_sum = (radius / gamma_f64(1)?).next_up();

    abs_sum.is_finite().then_some(Target::Bounded {
        exact: DoubleDouble::from_f64(midpoint),
        abs_sum,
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
