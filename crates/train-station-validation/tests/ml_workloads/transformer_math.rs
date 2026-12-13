//! Scalar F64 equations and analytic directional derivatives for the tied transformer.
//! This owner uses no Tensor, ATen, block or optimizer implementation.
use std::ops::{Add, Div, Mul, Sub};

use train_station_validation::ml_workload::{MaskKind, TiedTableFault, TransformerSpec};

use super::data::Values;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual {
    pub value: f64,
    pub slope: f64,
}

impl Dual {
    pub const fn constant(value: f64) -> Self {
        Self { value, slope: 0.0 }
    }

    fn exp(self) -> Self {
        let value = self.value.exp();
        Self {
            value,
            slope: value * self.slope,
        }
    }

    fn sqrt(self) -> Self {
        let value = self.value.sqrt();
        Self {
            value,
            slope: self.slope / (2.0 * value),
        }
    }

    fn tanh(self) -> Self {
        let value = self.value.tanh();
        Self {
            value,
            slope: (1.0 - value * value) * self.slope,
        }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            slope: self.slope + other.slope,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self {
            value: self.value - other.value,
            slope: self.slope - other.slope,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self {
            value: self.value * other.value,
            slope: self.slope * other.value + self.value * other.slope,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        Self {
            value: self.value / other.value,
            slope: (self.slope * other.value - self.value * other.slope)
                / (other.value * other.value),
        }
    }
}

fn sum(values: impl Iterator<Item = Dual>) -> Dual {
    values.fold(Dual::constant(0.0), |sum, value| sum + value)
}

fn linear(input: &[Dual], weight: &[Dual], bias: &[Dual]) -> Vec<Dual> {
    let outputs = bias.len();
    let width = weight.len() / outputs;
    input
        .chunks_exact(width)
        .flat_map(|row| {
            (0..outputs).map(move |output| {
                bias[output]
                    + sum((0..width).map(|inner| row[inner] * weight[output * width + inner]))
            })
        })
        .collect()
}

fn norm(input: &[Dual], gain: &[Dual], shift: &[Dual]) -> Vec<Dual> {
    let width = gain.len();
    let extent = Dual::constant(width as f64);
    input
        .chunks_exact(width)
        .flat_map(|row| {
            let mean = sum(row.iter().copied()) / extent;
            let variance = sum(row.iter().map(|&value| (value - mean) * (value - mean))) / extent;
            let deviation = (variance + Dual::constant(f64::from(1e-5f32))).sqrt();
            (0..width).map(move |feature| {
                (row[feature] - mean) / deviation * gain[feature] + shift[feature]
            })
        })
        .collect()
}

pub struct Trace {
    pub loss: Dual,
    pub output: Vec<Dual>,
    pub attended: Vec<Dual>,
    pub block: Vec<Dual>,
    pub embedded: Vec<Dual>,
}

fn lookup(table: &[Dual], ids: &Values, width: usize) -> Vec<Dual> {
    let Values::I64(ids) = ids else {
        unreachable!()
    };
    ids.iter()
        .flat_map(|&id| {
            table[id as usize * width..(id as usize + 1) * width]
                .iter()
                .copied()
        })
        .collect()
}

fn attention(
    parameters: &[Vec<Dual>],
    spec: &TransformerSpec,
    input: (&[Dual], &[Dual], Option<&[u8]>),
) -> Vec<Dual> {
    let (queries, context, mask) = input;
    let projected_queries = linear(queries, &parameters[3], &parameters[4]);
    let projected_keys = linear(context, &parameters[5], &parameters[6]);
    let projected_values = linear(context, &parameters[7], &parameters[8]);

    let head_width = spec.width / spec.heads;
    let mut merged = vec![Dual::constant(0.0); spec.batch * spec.queries * spec.width];

    for sample in 0..spec.batch {
        for query in 0..spec.queries {
            for head in 0..spec.heads {
                let q_offset = (sample * spec.queries + query) * spec.width + head * head_width;

                let allowed: Vec<_> = (0..spec.keys)
                    .filter(|&key| {
                        mask.map_or(key <= query, |mask| {
                            mask[(sample * spec.queries + query) * spec.keys + key] != 0
                        })
                    })
                    .collect();

                let scores: Vec<_> = allowed
                    .iter()
                    .map(|&key| {
                        let k_offset = (sample * spec.keys + key) * spec.width + head * head_width;
                        sum((0..head_width).map(|inner| {
                            projected_queries[q_offset + inner] * projected_keys[k_offset + inner]
                        })) / Dual::constant((head_width as f64).sqrt())
                    })
                    .collect();

                let top = scores
                    .iter()
                    .map(|score| score.value)
                    .fold(f64::NEG_INFINITY, f64::max);

                let weights: Vec<_> = scores
                    .iter()
                    .map(|&score| (score - Dual::constant(top)).exp())
                    .collect();
                let total = sum(weights.iter().copied());

                for inner in 0..head_width {
                    merged[q_offset + inner] =
                        sum(allowed.iter().zip(&weights).map(|(&key, &weight)| {
                            weight / total
                                * projected_values[(sample * spec.keys + key) * spec.width
                                    + head * head_width
                                    + inner]
                        }));
                }
            }
        }
    }

    linear(&merged, &parameters[9], &parameters[10])
}

pub fn forward(parameters: &[Vec<Dual>], spec: &TransformerSpec, data: &[Values]) -> Trace {
    let table: Vec<_> = parameters[0]
        .iter()
        .map(|&value| {
            if spec.table_fault == TiedTableFault::OmitLookup {
                Dual::constant(value.value)
            } else {
                value
            }
        })
        .collect();

    let embedded = lookup(&table, &data[0], spec.width);
    let queries = norm(&embedded, &parameters[1], &parameters[2]);

    let (context, mask) = if spec.mask == MaskKind::Explicit {
        let context = lookup(&table, &data[1], spec.width);
        let Values::Bool(mask) = &data[2] else {
            unreachable!()
        };
        (
            norm(&context, &parameters[1], &parameters[2]),
            Some(mask.as_slice()),
        )
    } else {
        (queries.clone(), None)
    };

    let attended = attention(parameters, spec, (&queries, &context, mask));
    let hidden: Vec<_> = embedded
        .iter()
        .zip(&attended)
        .map(|(&left, &right)| left + right)
        .collect();

    let normalized = norm(&hidden, &parameters[11], &parameters[12]);
    let inner: Vec<_> = linear(&normalized, &parameters[13], &parameters[14])
        .into_iter()
        .map(|value| {
            let argument = Dual::constant((2.0 / std::f64::consts::PI).sqrt())
                * (value + Dual::constant(0.044715) * value * value * value);
            Dual::constant(0.5) * value * (Dual::constant(1.0) + argument.tanh())
        })
        .collect();
    let feed = linear(&inner, &parameters[15], &parameters[16]);
    let block: Vec<_> = hidden
        .iter()
        .zip(feed)
        .map(|(&left, right)| left + right)
        .collect();

    let projection: Vec<_> = parameters[0]
        .iter()
        .map(|&value| {
            if spec.table_fault == TiedTableFault::OmitProjection {
                Dual::constant(value.value)
            } else {
                value
            }
        })
        .collect();

    let output = linear(
        &block,
        &projection,
        &vec![Dual::constant(0.0); spec.vocabulary],
    );

    let Values::F32(target) = data.last().unwrap() else {
        unreachable!()
    };
    let loss = sum(output.iter().zip(target).map(|(&value, &target)| {
        let error = value - Dual::constant(f64::from(target));
        error * error
    })) / Dual::constant(output.len() as f64);

    Trace {
        loss,
        output,
        attended,
        block,
        embedded,
    }
}

pub fn gradients(
    parameters: &mut [Vec<Dual>],
    spec: &TransformerSpec,
    data: &[Values],
) -> Vec<f64> {
    let mut gradients = Vec::new();

    for parameter in 0..parameters.len() {
        for index in 0..parameters[parameter].len() {
            parameters[parameter][index].slope = 1.0;
            gradients.push(forward(parameters, spec, data).loss.slope);
            parameters[parameter][index].slope = 0.0;
        }
    }

    gradients
}
