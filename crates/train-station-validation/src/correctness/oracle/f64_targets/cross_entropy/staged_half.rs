//! Outward expression-graph evaluation of the pinned half class-index loss boundaries.

use crate::contract::CrossEntropyWords;
use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::WideOperand;
use crate::correctness::oracle::training_interval::Interval;

use super::{Evaluation, Precision, negative};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Rounding {
    brain: bool,
    precision: Precision,
}

impl Rounding {
    fn stored(self, value: Interval) -> Interval {
        Interval {
            lo: decode(encode(value.lo, self.brain), self.brain),
            hi: decode(encode(value.hi, self.brain), self.brain),
        }
    }

    fn arithmetic(self, value: Interval) -> Interval {
        self.precision.round(value)
    }

    fn average(self, value: Interval, divisor: usize) -> Interval {
        self.stored(
            self.arithmetic(value.div(self.stored(Interval::point(f64::from(divisor as f32))))),
        )
    }

    fn smoothing_average(self, value: Interval, divisor: usize) -> Interval {
        self.stored(self.arithmetic(value.div(Interval::point(f64::from(divisor as f32)))))
    }

    fn logarithms(self, values: &[f64]) -> Vec<Interval> {
        let (maximum, denominator) = self.precision.normalizer(values);
        let total = self.stored(denominator);
        let logarithm = self.stored(self.precision.log(total));

        values
            .iter()
            .map(|&value| {
                self.stored(
                    self.arithmetic(
                        self.arithmetic(Interval::point(value).sub(Interval::point(maximum)))
                            .sub(logarithm),
                    ),
                )
            })
            .collect()
    }
}

struct Loss {
    rounding: Rounding,
    reduction: u64,
    smoothing: f64,
    valid: usize,
    classes: usize,
}

impl Loss {
    fn combine(&self, nll: Interval, smooth: Interval) -> Interval {
        if self.smoothing == 0.0 {
            return nll;
        }

        let alpha = self
            .rounding
            .arithmetic(Interval::point(1.0 - self.smoothing));
        let beta = self
            .rounding
            .arithmetic(Interval::point(self.smoothing / self.classes as f64));

        self.rounding.stored(
            self.rounding.arithmetic(
                self.rounding
                    .stored(self.rounding.arithmetic(alpha.mul(nll)))
                    .add(
                        self.rounding
                            .stored(self.rounding.arithmetic(beta.mul(smooth))),
                    ),
            ),
        )
    }

    fn gradient(&self, logged: &[Interval], incoming: f64, target: usize) -> Vec<Interval> {
        let rounding = self.rounding;
        let incoming = rounding.stored(Interval::point(incoming));
        let mut nll = if self.smoothing > 0.0 {
            rounding.stored(rounding.arithmetic(
                incoming.mul(rounding.arithmetic(Interval::point(1.0 - self.smoothing))),
            ))
        } else {
            incoming
        };
        let mut smooth =
            if self.smoothing > 0.0 {
                rounding.stored(rounding.arithmetic(incoming.mul(
                    rounding.arithmetic(Interval::point(self.smoothing / self.classes as f64)),
                )))
            } else {
                Interval::point(0.0)
            };

        if self.reduction == 1 {
            nll = rounding.average(nll, self.valid);
            smooth = rounding.smoothing_average(smooth, self.valid);
        }

        let contributions: Vec<_> = (0..self.classes)
            .map(|column| {
                let value = if column == target {
                    negative(nll)
                } else {
                    Interval::point(0.0)
                };
                if self.smoothing > 0.0 {
                    rounding.stored(rounding.arithmetic(value.sub(smooth)))
                } else {
                    value
                }
            })
            .collect();
        let total = rounding.precision.sum(&contributions);

        logged
            .iter()
            .zip(contributions)
            .map(|(&value, seed)| {
                rounding.arithmetic(
                    seed.sub(rounding.arithmetic(rounding.precision.exp(value).mul(total))),
                )
            })
            .collect()
    }

    fn nll_sum(&self, losses: &[Interval], targets: &[f64]) -> Interval {
        let count = losses.len();
        let logarithm = if count <= 1 {
            0
        } else {
            count.saturating_sub(1).ilog2() + 1
        };
        let power = 4usize.max(logarithm as usize / 8);
        let mask = (1usize << power) - 1;
        let mut partials = [Interval::point(0.0); 8];

        for (position, (&value, &target)) in losses.iter().zip(targets).enumerate() {
            if target < 0.0 {
                continue;
            }
            partials[0] = self
                .rounding
                .stored(self.rounding.arithmetic(partials[0].add(value)));

            for level in 0..7 {
                if position & (mask << (level * power)) != 0 {
                    break;
                }
                partials[level + 1] = self.rounding.stored(
                    self.rounding
                        .arithmetic(partials[level + 1].add(partials[level])),
                );
                partials[level] = Interval::point(0.0);
            }
        }

        partials
            .into_iter()
            .fold(Interval::point(0.0), |left, right| {
                self.rounding
                    .stored(self.rounding.arithmetic(left.add(right)))
            })
    }
}

pub(crate) fn evaluate(
    operands: &[WideOperand],
    (attributes, seed): (&[u8], Option<&[f64]>),
    brain: bool,
) -> Option<Evaluation> {
    let [source, targets] = operands else {
        return None;
    };

    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    let classes = *source.shape.get(usize::from(source.shape.len() > 1))?;
    let spatial = source.shape.iter().skip(2).product::<usize>();
    let rows = targets.values.len();

    let loss = Loss {
        rounding: Rounding {
            brain,
            precision: Precision { half: true },
        },
        reduction: words[0],
        smoothing: f64::from_bits(words[2]),
        valid: targets
            .values
            .iter()
            .filter(|&&target| target as i64 != words[1] as i64)
            .count(),
        classes,
    };
    let rounding = loss.rounding;
    let mut nll = vec![Interval::point(0.0); rows];
    let mut smooth = nll.clone();
    let mut gradient = vec![Interval::point(0.0); source.values.len()];

    for (row, &target) in targets.values.iter().enumerate() {
        let index = |column| (row / spatial * classes + column) * spatial + row % spatial;
        let values: Vec<_> = (0..classes)
            .map(|column| source.values[index(column)])
            .collect();
        let normalizable = values.iter().all(|value| !value.is_nan())
            && values
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .is_finite();

        if target as i64 == words[1] as i64 || !normalizable {
            if target as i64 != words[1] as i64 {
                nll[row] = Interval::point(f64::NAN);
                smooth[row] = nll[row];
            }

            if !normalizable {
                for column in 0..classes {
                    gradient[index(column)] = Interval::point(f64::NAN);
                }
            }

            continue;
        }

        let logged = rounding.logarithms(&values);
        nll[row] = negative(logged[target as usize]);
        smooth[row] = rounding.stored(negative(rounding.precision.sum(&logged)));

        if let Some(seed) = seed {
            let incoming = seed[if words[0] == 0 { row } else { 0 }];
            for (column, value) in loss
                .gradient(&logged, incoming, target as usize)
                .into_iter()
                .enumerate()
            {
                gradient[index(column)] = value;
            }
        }
    }

    let output = if words[0] == 0 {
        nll.into_iter()
            .zip(smooth)
            .map(|(nll, smooth)| loss.combine(nll, smooth))
            .collect()
    } else {
        let mut first = loss.nll_sum(&nll, &targets.values);
        let mut second = rounding.stored(rounding.precision.sum(&smooth));

        if words[0] == 1 {
            first = rounding.average(first, loss.valid);
            second = rounding.smoothing_average(second, loss.valid);
        }

        vec![loss.combine(first, second)]
    };

    Some(Evaluation {
        output,
        gradients: vec![gradient, vec![Interval::point(0.0); rows]],
    })
}

#[cfg(test)]
mod tests;
