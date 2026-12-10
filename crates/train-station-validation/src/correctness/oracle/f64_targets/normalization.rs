//! Outward IEEE enclosures for typed normalization, including each half opmath rounding.

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::contract::NormalizationWords;
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_vjp::SlotTargets;
use crate::correctness::oracle::training_interval::Interval;
use crate::correctness::oracle::training_statistics::{sum, sum_f32, tree};

mod half_layer;
pub(crate) use half_layer::evaluate as evaluate_half_layer;

#[derive(Clone, Copy, Debug)]
struct Moment {
    count: usize,
    mean: Interval,
    centered: Interval,
}

impl Moment {
    const EMPTY: Self = Self {
        count: 0,
        mean: Interval::point(0.0),
        centered: Interval::point(0.0),
    };

    fn combine(self, right: Self, half: bool) -> Self {
        if self.count == 0 {
            return right;
        }
        if right.count == 0 {
            return self;
        }

        let rounded = |value: Interval| round(value, half);
        let count = self.count + right.count;
        let delta = rounded(right.mean.sub(self.mean));
        let fraction = rounded(
            rounded(Interval::point(right.count as f64))
                .div(rounded(Interval::point(count as f64))),
        );
        let correction = rounded(rounded(delta.mul(delta)).mul(rounded(
            rounded(Interval::point(self.count as f64)).mul(fraction),
        )));

        Self {
            count,
            mean: rounded(self.mean.add(rounded(delta.mul(fraction)))),
            centered: rounded(rounded(self.centered.add(right.centered)).add(correction)),
        }
    }
}

fn round(value: Interval, half: bool) -> Interval {
    if half { value.f32() } else { value }
}

fn moments(values: &[f64], half: bool) -> Moment {
    let lanes = if half { 64 } else { 32 };
    let blocks: Vec<_> = values
        .chunks(lanes * 16)
        .map(|block| {
            let mut state = vec![Moment::EMPTY; lanes];

            for (index, &value) in block.iter().enumerate() {
                state[index % lanes] = state[index % lanes].combine(
                    Moment {
                        count: 1,
                        mean: Interval::point(value),
                        centered: Interval::point(0.0),
                    },
                    half,
                );
            }

            let mut width = lanes / 2;
            while width != 0 {
                for lane in 0..width {
                    state[lane] = state[lane].combine(state[lane + width], half);
                }
                width /= 2;
            }

            state[0]
        })
        .collect();

    if half {
        tree(&blocks, Moment::EMPTY, |left, right| {
            left.combine(right, true)
        })
    } else {
        tree(&blocks, Moment::EMPTY, |left, right| {
            left.combine(right, false)
        })
    }
}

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

    pub(crate) fn accepts_half(&self, actual: &[u8], slot: Option<usize>, brain: bool) -> bool {
        let expected = slot.map_or(self.output.as_slice(), |slot| {
            self.gradients[slot].as_slice()
        });
        actual.len() == expected.len() * 2
            && actual
                .as_chunks::<2>()
                .0
                .iter()
                .zip(expected)
                .all(|(bytes, target)| {
                    let value =
                        crate::correctness::dtype_half::decode(u16::from_le_bytes(*bytes), brain);
                    if target.lo.is_nan() && target.hi.is_nan() {
                        return value.is_nan();
                    }
                    if target.lo != target.hi && (!target.lo.is_finite() || !target.hi.is_finite())
                    {
                        return false;
                    }
                    let lower_bits = crate::correctness::dtype_half::encode(target.lo, brain);
                    let upper_bits = crate::correctness::dtype_half::encode(target.hi, brain);
                    if lower_bits == upper_bits {
                        return u16::from_le_bytes(*bytes) == lower_bits;
                    }
                    let lower = crate::correctness::dtype_half::decode(lower_bits, brain);
                    let upper = crate::correctness::dtype_half::decode(upper_bits, brain);
                    value >= lower && value <= upper
                })
    }
}

pub(crate) fn evaluate(
    family: &str,
    operands: &[WideOperand],
    (attributes, seed): (&[u8], Option<&[f64]>),
    half: bool,
) -> Option<Evaluation> {
    let words = NormalizationWords::decode(attributes).ok()?.0;
    let input = operands.first()?;
    let rank = usize::try_from(words[0]).ok()?;

    if rank == 0 || rank > input.shape.len() {
        return None;
    }

    let extent: usize = input.shape[input.shape.len() - rank..].iter().product();
    let rows: usize = input.shape[..input.shape.len() - rank].iter().product();
    let layer = family.starts_with("layer_norm");
    let weight = words[1] & 1 != 0;
    let bias = words[1] & 2 != 0;

    if operands.len() != 1 + usize::from(weight) + usize::from(bias)
        || seed.is_some_and(|seed| seed.len() != input.values.len())
    {
        return None;
    }

    let rounded = |value| round(value, half);
    let count = rounded(Interval::point(extent as f64));
    let reducing = |terms: &[Interval]| if half { sum_f32(terms) } else { sum(terms) };
    let mut result = Evaluation {
        output: vec![Interval::point(0.0); input.values.len()],
        gradients: operands
            .iter()
            .map(|operand| vec![Interval::point(0.0); operand.values.len()])
            .collect(),
    };
    let mut parameters: Vec<Vec<Vec<Interval>>> = operands
        .iter()
        .skip(1)
        .map(|_| (0..extent).map(|_| Vec::with_capacity(rows)).collect())
        .collect();

    if extent == 0 {
        return Some(result);
    }

    for row in 0..rows {
        let values = &input.values[row * extent..(row + 1) * extent];
        let (mean, variance) = if layer {
            let state = moments(values, half);
            (state.mean, rounded(state.centered.div(count)))
        } else {
            let squares: Vec<_> = values
                .iter()
                .map(|&value| rounded(Interval::point(value).mul(Interval::point(value))))
                .collect();
            (Interval::point(0.0), rounded(reducing(&squares).div(count)))
        };
        let inverse = rounded(Interval::point(1.0).div(rounded(
            rounded(variance.add(rounded(Interval::point(f64::from_bits(words[2]))))).sqrt(),
        )));
        let unit: Vec<_> = values
            .iter()
            .map(|&value| rounded(rounded(Interval::point(value).sub(mean)).mul(inverse)))
            .collect();

        let mut weighted = Vec::with_capacity(extent);

        for column in 0..extent {
            let index = row * extent + column;
            let mut value = unit[column];

            if weight {
                value = rounded(value.mul(Interval::point(operands[1].values[column])));
            }

            if bias {
                value = rounded(value.add(Interval::point(
                    operands[1 + usize::from(weight)].values[column],
                )));
            }

            result.output[index] = value;

            if let Some(seed) = seed {
                let incoming = Interval::point(seed[index]);
                weighted.push(if weight {
                    rounded(incoming.mul(Interval::point(operands[1].values[column])))
                } else {
                    incoming
                });

                if weight {
                    parameters[0][column].push(rounded(incoming.mul(unit[column])));
                }
                if bias {
                    parameters[usize::from(weight)][column].push(incoming);
                }
            }
        }

        if seed.is_some() {
            let average = if layer {
                rounded(reducing(&weighted).div(count))
            } else {
                Interval::point(0.0)
            };

            let products: Vec<_> = weighted
                .iter()
                .zip(&unit)
                .map(|(&seed, &unit)| rounded(seed.mul(unit)))
                .collect();
            let average_product = rounded(reducing(&products).div(count));

            for column in 0..extent {
                result.gradients[0][row * extent + column] = rounded(
                    rounded(
                        rounded(weighted[column].sub(average))
                            .sub(rounded(unit[column].mul(average_product))),
                    )
                    .mul(inverse),
                );
            }
        }
    }

    for (slot, columns) in parameters.iter().enumerate() {
        for (column, terms) in columns.iter().enumerate() {
            result.gradients[slot + 1][column] = reducing(terms);
        }
    }

    Some(result)
}

fn target(value: Interval) -> Option<Target> {
    if value.lo == value.hi || (value.lo.is_nan() && value.hi.is_nan()) {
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

pub(super) fn forward(
    family: &str,
    operands: &[WideOperand],
    attributes: &[u8],
) -> Option<ForwardTargets> {
    Some(ForwardTargets {
        targets: evaluate(family, operands, (attributes, None), false)?
            .output
            .into_iter()
            .map(target)
            .collect::<Option<_>>()?,
        narrow: false,
    })
}

pub(in crate::correctness::oracle) fn vjp(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    evaluate(family, operands, (attributes, Some(seed)), false)?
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
