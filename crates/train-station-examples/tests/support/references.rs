//! Independent f64 reference models written from the definitions: recurrent cells unrolled over
//! steps, multi-head attention, and layer normalization. Shared by the network tests.
#![allow(dead_code)]
use train_station_examples::layers::norm::EPSILON;

use super::{matmul, transpose};

pub fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// One recurrent step in f64 for each cell kind; `parameters` follow the store order.
pub fn step_reference(
    kind: usize,
    parameters: &[Vec<f64>],
    (x, state): (&[f64], &mut (Vec<f64>, Vec<f64>)),
) {
    let (batch, input, hidden) = (2, 3, 4);
    let (previous_hidden, previous_cell) = (state.0.clone(), state.1.clone());

    let gates = if kind == 0 {
        1
    } else if kind == 1 {
        3
    } else {
        4
    };
    let from_x = matmul(
        x,
        &transpose(&parameters[0], (gates * hidden, input)),
        (batch, input, gates * hidden),
    );
    let from_h = matmul(
        &previous_hidden,
        &transpose(&parameters[1], (gates * hidden, hidden)),
        (batch, hidden, gates * hidden),
    );
    let at = |fused: &[f64], row: usize, gate: usize, unit: usize| {
        fused[row * gates * hidden + gate * hidden + unit]
    };

    for row in 0..batch {
        for unit in 0..hidden {
            let index = row * hidden + unit;
            match kind {
                0 => {
                    state.0[index] = (at(&from_x, row, 0, unit)
                        + parameters[2][unit]
                        + at(&from_h, row, 0, unit))
                    .tanh()
                }
                1 => {
                    let bias_at =
                        |gate: usize, which: usize| parameters[2 + which][gate * hidden + unit];
                    let reset = sigmoid(
                        at(&from_x, row, 0, unit)
                            + bias_at(0, 0)
                            + at(&from_h, row, 0, unit)
                            + bias_at(0, 1),
                    );
                    let update = sigmoid(
                        at(&from_x, row, 1, unit)
                            + bias_at(1, 0)
                            + at(&from_h, row, 1, unit)
                            + bias_at(1, 1),
                    );
                    let candidate = (at(&from_x, row, 2, unit)
                        + bias_at(2, 0)
                        + reset * (at(&from_h, row, 2, unit) + bias_at(2, 1)))
                    .tanh();
                    state.0[index] = (1.0 - update) * candidate + update * previous_hidden[index];
                }
                _ => {
                    let pre = |gate: usize| {
                        at(&from_x, row, gate, unit)
                            + at(&from_h, row, gate, unit)
                            + parameters[2][gate * hidden + unit]
                    };
                    let cell =
                        sigmoid(pre(1)) * previous_cell[index] + sigmoid(pre(0)) * pre(2).tanh();
                    state.1[index] = cell;
                    state.0[index] = sigmoid(pre(3)) * cell.tanh();
                }
            }
        }
    }
}

pub fn unroll_reference(kind: usize, parameters: &[Vec<f64>], inputs: &[Vec<f64>]) -> Vec<f64> {
    let mut state = (vec![0.0; 8], vec![0.0; 8]);
    for x in inputs {
        step_reference(kind, parameters, (x, &mut state));
    }
    state.0
}

pub fn linear(
    input: &[f64],
    (weight, bias): (&[f64], &[f64]),
    (rows, inner): (usize, usize),
) -> Vec<f64> {
    let width = bias.len();
    let product = matmul(
        input,
        &transpose(weight, (width, inner)),
        (rows, inner, width),
    );
    product
        .iter()
        .enumerate()
        .map(|(i, value)| value + bias[i % width])
        .collect()
}

pub struct Shape {
    pub batch: usize,
    pub queries: usize,
    pub keys: usize,
    pub width: usize,
    pub heads: usize,
}

/// Multi-head attention in f64; `allowed(query, key)` is true where the key participates.
pub fn attention_reference(
    (queries, context): (&[f64], &[f64]),
    (parameters, shape): (&[Vec<f64>], &Shape),
    allowed: &dyn Fn(usize, usize) -> bool,
) -> Vec<f64> {
    let Shape {
        batch,
        queries: q_len,
        keys: k_len,
        width,
        heads,
    } = *shape;
    let head = width / heads;
    let project = |input: &[f64], rows: usize, which: usize| {
        linear(
            input,
            (&parameters[2 * which], &parameters[2 * which + 1]),
            (rows, width),
        )
    };

    let (query, key, value) = (
        project(queries, batch * q_len, 0),
        project(context, batch * k_len, 1),
        project(context, batch * k_len, 2),
    );

    let mut merged = vec![0.0; batch * q_len * width];
    for sample in 0..batch {
        for head_index in 0..heads {
            for i in 0..q_len {
                let score = |j: usize| -> f64 {
                    (0..head)
                        .map(|offset| {
                            query[(sample * q_len + i) * width + head_index * head + offset]
                                * key[(sample * k_len + j) * width + head_index * head + offset]
                        })
                        .sum::<f64>()
                        / (head as f64).sqrt()
                };
                let live: Vec<usize> = (0..k_len).filter(|&j| allowed(i, j)).collect();

                if live.is_empty() {
                    continue;
                }

                let top = live
                    .iter()
                    .map(|&j| score(j))
                    .fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = live.iter().map(|&j| (score(j) - top).exp()).sum();

                for offset in 0..head {
                    merged[(sample * q_len + i) * width + head_index * head + offset] = live
                        .iter()
                        .map(|&j| {
                            (score(j) - top).exp() / total
                                * value[(sample * k_len + j) * width + head_index * head + offset]
                        })
                        .sum();
                }
            }
        }
    }

    linear(
        &merged,
        (&parameters[6], &parameters[7]),
        (batch * q_len, width),
    )
}

pub fn layer_norm_reference(input: &[f64], (gain, shift): (&[f64], &[f64])) -> Vec<f64> {
    let width = gain.len();
    input
        .chunks(width)
        .flat_map(|row| {
            let mean = row.iter().sum::<f64>() / width as f64;
            let variance =
                row.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / width as f64;
            let scale = 1.0 / (variance + f64::from(EPSILON)).sqrt();
            row.iter()
                .enumerate()
                .map(|(i, value)| (value - mean) * scale * gain[i] + shift[i])
                .collect::<Vec<_>>()
        })
        .collect()
}
