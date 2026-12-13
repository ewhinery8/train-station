//! Independent F64 oracles for `bmm` and `linear`. Not LibTorch and not the kernels.

use train_station::contraction_depth;

use crate::correctness::oracle::ddouble::{abs_dot_dd, dot_dd};
use crate::correctness::oracle::eval::OracleValues;
use crate::correctness::oracle::types::SignedZeroRule;

pub(super) fn bmm_values(inputs: &[Vec<f64>], shapes: &[Vec<usize>]) -> Option<OracleValues> {
    let (left, right) = pair(inputs)?;
    let (batch, rows, k, cols) = bmm_dims(shapes)?;
    if left.len() != batch * rows * k || right.len() != batch * k * cols {
        return None;
    }

    let mut values = Vec::with_capacity(batch * rows * cols);
    let mut abs_sums = Vec::with_capacity(batch * rows * cols);
    let mut uncertainty = Vec::with_capacity(batch * rows * cols);
    let mut left_terms = vec![0.0; k];
    let mut right_terms = vec![0.0; k];

    for index in 0..batch {
        for row in 0..rows {
            for col in 0..cols {
                for term in 0..k {
                    left_terms[term] = left[(index * rows + row) * k + term];
                    right_terms[term] = right[(index * k + term) * cols + col];
                }
                push_dot(
                    &mut values,
                    &mut abs_sums,
                    &mut uncertainty,
                    &left_terms,
                    &right_terms,
                    k,
                );
            }
        }
    }

    Some(contraction_oracle(values, abs_sums, uncertainty, k))
}

pub(super) fn linear_values(inputs: &[Vec<f64>], shapes: &[Vec<usize>]) -> Option<OracleValues> {
    let (input, weight, bias) = linear_parts(inputs, shapes)?;
    let count = input.prefix * input.outputs;

    let mut values = Vec::with_capacity(count);
    let mut abs_sums = Vec::with_capacity(count);
    let mut uncertainty = Vec::with_capacity(count);
    let mut left_terms = vec![0.0; input.k];
    let mut right_terms = vec![0.0; input.k];

    for row in 0..input.prefix {
        for col in 0..input.outputs {
            for term in 0..input.k {
                left_terms[term] = input.values[row * input.k + term];
                right_terms[term] = weight_term(weight, col, term, input.k);
            }
            let shift = bias.map(|bias| bias_term(bias, col));

            if left_terms
                .iter()
                .chain(&right_terms)
                .chain(&shift)
                .any(|value| !value.is_finite())
            {
                // A nonfinite term fixes the IEEE result (NaN, or one signed infinity); the
                // double-double error terms would be NaN, so the plain F64 chain stands in.
                let chain = left_terms
                    .iter()
                    .zip(&right_terms)
                    .fold(0.0f64, |sum, (left_term, right_term)| {
                        sum + left_term * right_term
                    });
                values.push(chain + shift.unwrap_or(0.0));
                abs_sums.push(1.0);
                uncertainty.push(0.0);
                continue;
            }

            let mut dot = dot_dd(&left_terms, &right_terms);
            let mut abs = abs_dot_dd(&left_terms, &right_terms).value();
            if let Some(shift) = shift {
                dot = dot.add_f64(shift);
                abs += shift.abs();
            }

            values.push(dot.value());
            abs_sums.push(abs);
            let depth = input.k + usize::from(bias.is_some());
            uncertainty.push(dot.lo().abs() + (depth as f64) * f64::EPSILON * abs.max(1.0));
        }
    }

    let depth = input.k + usize::from(bias.is_some());
    Some(contraction_oracle(values, abs_sums, uncertainty, depth))
}

pub(super) fn bmm_vjp(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
) -> Option<Vec<Vec<f64>>> {
    let (batch, rows, k, cols) = bmm_dims(shapes)?;
    let (left, right) = pair(inputs)?;
    if seed.len() != batch * rows * cols {
        return None;
    }

    let mut d_left = vec![0.0; left.len()];
    let mut d_right = vec![0.0; right.len()];

    for index in 0..batch {
        for row in 0..rows {
            for col in 0..cols {
                let grad = seed[(index * rows + row) * cols + col];
                for term in 0..k {
                    d_left[(index * rows + row) * k + term] +=
                        grad * right[(index * k + term) * cols + col];
                    d_right[(index * k + term) * cols + col] +=
                        grad * left[(index * rows + row) * k + term];
                }
            }
        }
    }

    Some(vec![d_left, d_right])
}

pub(super) fn linear_vjp(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
) -> Option<Vec<Vec<f64>>> {
    let (input, weight, bias) = linear_parts(inputs, shapes)?;
    if seed.len() != input.prefix * input.outputs {
        return None;
    }

    let mut d_input = vec![0.0; input.values.len()];
    let mut d_weight = vec![0.0; weight.values.len()];

    for row in 0..input.prefix {
        for col in 0..input.outputs {
            let grad = seed[row * input.outputs + col];
            for term in 0..input.k {
                let x = input.values[row * input.k + term];
                let w = weight_term(weight, col, term, input.k);
                d_input[row * input.k + term] += grad * w;
                let slot = weight_index(weight, col, term, input.k);
                d_weight[slot] += grad * x;
            }
        }
    }

    let mut grads = vec![d_input, d_weight];
    if let Some(bias) = bias {
        grads.push(bias_gradient(seed, input, bias));
    }

    Some(grads)
}

#[derive(Clone, Copy)]
struct Matrix<'a> {
    values: &'a [f64],
    prefix: usize,
    k: usize,
    outputs: usize,
}

#[derive(Clone, Copy)]
struct Weight<'a> {
    values: &'a [f64],
    vector: bool,
}

#[derive(Clone, Copy)]
struct Bias<'a> {
    values: &'a [f64],
    scalar: bool,
}

fn linear_parts<'a>(
    inputs: &'a [Vec<f64>],
    shapes: &'a [Vec<usize>],
) -> Option<(Matrix<'a>, Weight<'a>, Option<Bias<'a>>)> {
    let input_shape = shapes.first()?;
    let weight_shape = shapes.get(1)?;
    if input_shape.is_empty() {
        return None;
    }

    let k = *input_shape.last()?;
    let (vector, outputs) = match weight_shape.as_slice() {
        [features] if *features == k => (true, 1),
        [n, features] if *features == k => (false, *n),
        _ => return None,
    };

    let prefix = input_shape[..input_shape.len() - 1].iter().product();
    let input = inputs.first()?;
    let weight = inputs.get(1)?;

    if input.len() != prefix * k || weight.len() != weight_shape.iter().product::<usize>() {
        return None;
    }

    let bias = match inputs.get(2) {
        None => None,
        Some(values) => {
            let shape = shapes.get(2)?;
            let scalar = shape.is_empty();
            if scalar && values.len() != 1 {
                return None;
            }
            if !scalar && shape != &[outputs] {
                return None;
            }
            Some(Bias { values, scalar })
        }
    };

    Some((
        Matrix {
            values: input,
            prefix,
            k,
            outputs,
        },
        Weight {
            values: weight,
            vector,
        },
        bias,
    ))
}

fn bmm_dims(shapes: &[Vec<usize>]) -> Option<(usize, usize, usize, usize)> {
    let left = shapes.first()?.as_slice();
    let right = shapes.get(1)?.as_slice();
    let [batch, rows, k] = *left else {
        return None;
    };
    let [right_batch, right_k, cols] = *right else {
        return None;
    };

    if batch != right_batch || k != right_k {
        return None;
    }

    Some((batch, rows, k, cols))
}

fn weight_term(weight: Weight<'_>, col: usize, term: usize, k: usize) -> f64 {
    weight.values[weight_index(weight, col, term, k)]
}

fn weight_index(weight: Weight<'_>, col: usize, term: usize, k: usize) -> usize {
    if weight.vector { term } else { col * k + term }
}

fn bias_term(bias: Bias<'_>, col: usize) -> f64 {
    if bias.scalar {
        bias.values[0]
    } else {
        bias.values[col]
    }
}

fn bias_gradient(seed: &[f64], input: Matrix<'_>, bias: Bias<'_>) -> Vec<f64> {
    if bias.scalar {
        return vec![seed.iter().sum()];
    }

    let mut gradient = vec![0.0; bias.values.len()];
    for row in 0..input.prefix {
        for col in 0..input.outputs {
            gradient[col] += seed[row * input.outputs + col];
        }
    }

    gradient
}

fn push_dot(
    values: &mut Vec<f64>,
    abs_sums: &mut Vec<f64>,
    uncertainty: &mut Vec<f64>,
    left: &[f64],
    right: &[f64],
    k: usize,
) {
    let dot = dot_dd(left, right);
    let abs = abs_dot_dd(left, right).value();
    values.push(dot.value());
    abs_sums.push(abs);
    uncertainty.push(dot.lo().abs() + (k as f64) * f64::EPSILON * abs.max(1.0));
}

fn contraction_oracle(
    values: Vec<f64>,
    abs_sums: Vec<f64>,
    uncertainty: Vec<f64>,
    depth: usize,
) -> OracleValues {
    let count = values.len();
    OracleValues {
        values,
        abs_sums,
        depths: vec![contraction_depth(depth); count],
        uncertainty,
        exactness: "double_double_dot_enclosure",
        signed_zeros: SignedZeroRule::Exact,
        bool_bytes: None,
    }
}

fn pair(inputs: &[Vec<f64>]) -> Option<(&[f64], &[f64])> {
    Some((inputs.first()?.as_slice(), inputs.get(1)?.as_slice()))
}
