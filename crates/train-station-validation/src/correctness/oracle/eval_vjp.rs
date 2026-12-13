//! F64 mathematical VJP formulas for shipped ops. Never calls crate kernels or LibTorch.

use std::f64::consts::{LN_2, LN_10};

use crate::correctness::oracle::eval::pow_f64;
use crate::correctness::oracle::eval_broadcast::{
    MatmulGeometry, broadcast_offset, for_each_broadcast, pair, widen,
};
use crate::correctness::oracle::types::{is_convolution_family, is_training_family};

/// As [`evaluate_vjp`] for a case whose index dtype the F32 logical form cannot
/// carry exactly: the exact integers ride in `typed`.
pub fn evaluate_vjp_typed(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    seed: &[f32],
    body: (&[u8], &super::eval_select::TypedInputs),
) -> Option<Vec<Vec<f64>>> {
    if super::eval_select::handles(family) {
        let seed: Vec<f64> = seed.iter().map(|value| f64::from(*value)).collect();
        return super::eval_select::vjp(family, &widen(inputs), shapes, &seed, body);
    }
    evaluate_vjp(family, inputs, shapes, seed, body.0)
}

/// F64 VJP for smooth points of shipped elementwise / reduction families.
pub fn evaluate_vjp(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    seed: &[f32],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let inputs = widen(inputs);
    let inputs = inputs.as_slice();
    let seed: Vec<f64> = seed.iter().map(|value| *value as f64).collect();
    let seed = seed.as_slice();

    Some(match family {
        "add" => broadcast_vjp(inputs, shapes, seed, |_, _, gradient| (gradient, gradient)),
        "sub" => broadcast_vjp(inputs, shapes, seed, |_, _, gradient| (gradient, -gradient)),
        "addcmul" | "addcdiv" if attributes.is_empty() => {
            super::eval_ternary::vjp(family, inputs, shapes, seed)?
        }
        "lerp" => broadcast_vjp(inputs, shapes, seed, |_, _, gradient| {
            (0.5 * gradient, 0.5 * gradient)
        }),
        "mul" => broadcast_vjp(inputs, shapes, seed, |left, right, gradient| {
            (gradient * right, gradient * left)
        }),
        "div" => broadcast_vjp(inputs, shapes, seed, |left, right, gradient| {
            (gradient / right, -gradient * left / (right * right))
        }),
        "pow" => pow_broadcast_vjp(inputs, shapes, seed, |base, exponent, gradient| {
            let da = super::pow_base_model::pow_base_expectation(
                base as f32,
                exponent as f32,
                gradient as f32,
            )
            .declared();

            // ATen multiplies the seed by `where(x == 0 && b >= 0, 0, x^b ln x)`: a finite seed
            // gives a zero of its sign, a nonfinite seed NaN; a negative base is NaN.
            let db = if base == 0.0 && exponent >= 0.0 && gradient.is_finite() {
                0.0_f64.copysign(gradient)
            } else if base > 0.0 {
                gradient * pow_f64(base, exponent) * base.ln()
            } else {
                f64::NAN
            };

            (da, db)
        }),
        "fmod" => broadcast_vjp(inputs, shapes, seed, |left, right, gradient| {
            (gradient, -gradient * (left / right).trunc())
        }),
        "matmul" => matmul_vjp(inputs, shapes, seed)?,
        "bmm" => super::eval_projection::bmm_vjp(inputs, shapes, seed)?,
        "linear" => super::eval_projection::linear_vjp(inputs, shapes, seed)?,
        family if is_convolution_family(family) => {
            super::eval_conv::gradients(family, inputs, shapes, attributes, seed)?
                .into_iter()
                .map(|oracle| oracle.values)
                .collect()
        }
        family if is_training_family(family) => {
            super::eval_training::vjp(family, (inputs, shapes), (attributes, seed))?
        }
        _ => return unary_and_reduction_vjp(family, inputs, shapes, seed, attributes),
    })
}

/// Unary smooth and reduction families of [`evaluate_vjp`].
fn unary_and_reduction_vjp(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    Some(match family {
        "square" => unary_vjp(inputs, seed, |x, gradient| 2.0 * x * gradient),
        "sum" => {
            let gradient = seed.first().copied().unwrap_or(1.0);
            vec![vec![gradient; inputs.first().map_or(0, Vec::len)]]
        }
        "sum_dims" | "product" | "mean" | "min" | "max" => {
            super::eval_reduce::reduce_vjp(family, inputs, shapes, seed, attributes)
        }
        "copy" => {
            let dest_len = inputs.first().map_or(0, Vec::len);
            vec![vec![0.0; dest_len], seed.to_vec()]
        }
        "fill" => vec![vec![0.0; inputs.first().map_or(0, Vec::len)]],
        "pow_scalar" => {
            let exponent = match attributes {
                [first_byte, second_byte, third_byte, fourth_byte, ..] => {
                    f32::from_le_bytes([*first_byte, *second_byte, *third_byte, *fourth_byte])
                        as f64
                }
                _ => 0.0,
            };
            unary_vjp(inputs, seed, |x, gradient| {
                super::pow_base_model::pow_base_expectation(
                    x as f32,
                    exponent as f32,
                    gradient as f32,
                )
                .declared()
            })
        }
        "exp" => unary_vjp(inputs, seed, |x, gradient| gradient * x.exp()),
        "exp2" => unary_vjp(inputs, seed, |x, gradient| gradient * x.exp2() * LN_2),
        "expm1" => unary_vjp(inputs, seed, |x, gradient| gradient * x.exp()),
        "log" => unary_vjp(inputs, seed, |x, gradient| gradient / x),
        "log2" => unary_vjp(inputs, seed, |x, gradient| gradient / (x * LN_2)),
        "log10" => unary_vjp(inputs, seed, |x, gradient| gradient / (x * LN_10)),
        "log1p" => unary_vjp(inputs, seed, |x, gradient| gradient / (1.0 + x)),
        "sqrt" => unary_vjp(inputs, seed, |x, gradient| gradient / (2.0 * x.sqrt())),
        "rsqrt" => unary_vjp(inputs, seed, |x, gradient| {
            let y = 1.0 / x.sqrt();
            -0.5 * gradient * y * y * y
        }),
        "reciprocal" => unary_vjp(inputs, seed, |x, gradient| -gradient / (x * x)),
        // torch `abs_backward`: `grad * sgn(x)`; sgn is 0 at ±0 and NaN.
        "abs" => unary_vjp(inputs, seed, |x, gradient| {
            if x > 0.0 {
                gradient
            } else if x < 0.0 {
                -gradient
            } else {
                0.0
            }
        }),
        "neg" => unary_vjp(inputs, seed, |_, gradient| -gradient),
        "sign" => unary_vjp(inputs, seed, |_, _| 0.0),
        "sin" => unary_vjp(inputs, seed, |x, gradient| gradient * x.cos()),
        "cos" => unary_vjp(inputs, seed, |x, gradient| -gradient * x.sin()),
        "tan" => unary_vjp(inputs, seed, |x, gradient| {
            gradient * (1.0 + x.tan() * x.tan())
        }),
        "asin" => unary_vjp(inputs, seed, |x, gradient| gradient / (1.0 - x * x).sqrt()),
        "acos" => unary_vjp(inputs, seed, |x, gradient| -gradient / (1.0 - x * x).sqrt()),
        "atan" => unary_vjp(inputs, seed, |x, gradient| gradient / (1.0 + x * x)),
        "sinh" => unary_vjp(inputs, seed, |x, gradient| gradient * x.cosh()),
        "cosh" => unary_vjp(inputs, seed, |x, gradient| gradient * x.sinh()),
        "tanh" => unary_vjp(inputs, seed, |x, gradient| {
            // `sech²(x) = 4 / (e^x + e^-x)²`. `1 - tanh(x)^2` cancels in f64 once
            // `|x|` exceeds about 27 ln 2; `exp(x)` overflowing to `inf` gives 0.
            let sum = x.exp() + (-x).exp();
            gradient * 4.0 / (sum * sum)
        }),
        "asinh" => unary_vjp(inputs, seed, |x, gradient| gradient / (1.0 + x * x).sqrt()),
        "acosh" => unary_vjp(inputs, seed, |x, gradient| gradient / (x * x - 1.0).sqrt()),
        "atanh" => unary_vjp(inputs, seed, |x, gradient| gradient / (1.0 - x * x)),
        "erf" => unary_vjp(inputs, seed, |x, gradient| {
            gradient * (2.0 / std::f64::consts::PI.sqrt()) * (-x * x).exp()
        }),
        "erfc" => unary_vjp(inputs, seed, |x, gradient| {
            -gradient * (2.0 / std::f64::consts::PI.sqrt()) * (-x * x).exp()
        }),
        _ => return activation_and_structural_vjp(family, inputs, shapes, seed, attributes),
    })
}

/// Binary-extremum, activation, normalization and structural families of [`evaluate_vjp`];
/// anything else is a logical-form select family.
fn activation_and_structural_vjp(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    Some(match family {
        "logaddexp" => broadcast_vjp(inputs, shapes, seed, |left, right, grad| {
            let left_weight = logistic_f64(left - right);
            let right_weight = logistic_f64(right - left);
            (grad * left_weight, grad * right_weight)
        }),
        "maximum" => broadcast_vjp(inputs, shapes, seed, |left, right, grad| {
            extremum_grad(left, right, grad, true)
        }),
        "minimum" => broadcast_vjp(inputs, shapes, seed, |left, right, grad| {
            extremum_grad(left, right, grad, false)
        }),
        "atan2" => broadcast_vjp(inputs, shapes, seed, |y, x, gradient| {
            let den = x * x + y * y;
            (gradient * x / den, -gradient * y / den)
        }),
        "relu" => unary_vjp(
            inputs,
            seed,
            |x, gradient| if x <= 0.0 { 0.0 } else { gradient },
        ),
        "leaky_relu" => {
            let slope = super::eval::attribute_f32(attributes);
            unary_vjp(inputs, seed, move |x, gradient| {
                if x > 0.0 { gradient } else { gradient * slope }
            })
        }
        "sigmoid" => unary_vjp(inputs, seed, |x, gradient| {
            // `s*(1-s)` cancels once `s` rounds to 1. The slope is `exp(-|x|)/(1+exp(-|x|))^2`.
            let exp = (-x.abs()).exp();
            let denom = 1.0 + exp;
            gradient * exp / (denom * denom)
        }),
        "silu" => unary_vjp(inputs, seed, |x, gradient| {
            let sigmoid = sigmoid_oracle(x);
            let exp = (-x.abs()).exp();
            let denom = 1.0 + exp;
            gradient * (sigmoid + x * exp / (denom * denom))
        }),
        "gelu" => unary_vjp(inputs, seed, {
            let tanh = attributes.first().copied() == Some(1);
            move |x, gradient| super::eval_act::gelu_grad_f64(x, gradient, tanh)
        }),
        "clamp" => {
            let bounds = super::eval_act::clamp_pair(attributes);
            unary_vjp(inputs, seed, move |x, gradient| {
                // ATen's scalar-bound `clamp_backward`: strictly between the bounds. NaN input,
                // NaN bounds and reversed or equal bounds all fail the comparison.
                if super::eval_act::clamp_passes(x, bounds, attributes) {
                    gradient
                } else {
                    0.0
                }
            })
        }
        "softmax" => softmax_grad(inputs, shapes, seed, attributes),
        "norm" | "var" | "std" | "logsumexp" | "log_softmax" | "cumsum" | "cumprod" => {
            super::eval_stats::stats_vjp(family, inputs, shapes, seed, attributes)
        }
        "where_cond" => where_grad(inputs, shapes, seed),
        "stack" => super::eval_compose::stack_vjp((inputs, shapes), seed, attributes)?,
        "concatenate" => super::eval_compose::concatenate_vjp(shapes, seed, attributes)?,
        "select" => super::eval_compose::select_vjp(shapes, seed, attributes)?,
        "unfold" => super::eval_compose::unfold_vjp(shapes, seed, attributes)?,
        "compact" => super::eval_compose::compact_vjp(seed)?,
        "index" => super::eval_index::index_vjp(shapes, seed, attributes)?,
        "set_index" => super::eval_index::set_index_vjp(shapes, seed, attributes)?,
        _ => return super::eval_select::vjp_f32_logical(family, inputs, shapes, seed, attributes),
    })
}

fn sigmoid_oracle(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn softmax_grad(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Vec<Vec<f64>> {
    if super::eval::first(inputs).is_empty() {
        return vec![Vec::new()];
    }
    let shape = shapes.first().cloned().unwrap_or_default();
    let forward = super::eval::evaluate_forward_f64(
        "softmax",
        inputs,
        std::slice::from_ref(&shape),
        attributes,
    );
    let output = forward.map(|oracle| oracle.values).unwrap_or_default();
    let axis = super::eval_act::softmax_dim(attributes, shape.len());
    let extent = shape.get(axis).copied().unwrap_or(1);

    let rows = if shape.is_empty() {
        1
    } else {
        shape
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != axis)
            .map(|(_, dim)| *dim)
            .product()
    };

    let flat_index = |row: usize, index: usize| {
        if shape.is_empty() {
            0
        } else {
            super::eval_act::softmax_index(&shape, axis, row, index)
        }
    };

    let mut grad = vec![0.0; output.len()];
    for row in 0..rows {
        let mut dot = 0.0;
        for index in 0..extent {
            let flat = flat_index(row, index);
            dot +=
                seed.get(flat).copied().unwrap_or(0.0) * output.get(flat).copied().unwrap_or(0.0);
        }

        for index in 0..extent {
            let flat = flat_index(row, index);
            let y = output.get(flat).copied().unwrap_or(0.0);
            let gradient = seed.get(flat).copied().unwrap_or(0.0);
            if flat < grad.len() {
                grad[flat] = y * (gradient - dot);
            }
        }
    }

    vec![grad]
}

fn where_grad(inputs: &[Vec<f64>], shapes: &[Vec<usize>], seed: &[f64]) -> Vec<Vec<f64>> {
    let out = super::eval_broadcast::broadcast_shape(shapes);
    let count = if out.is_empty() {
        1
    } else {
        out.iter().product()
    };
    let taken = inputs.first().map(Vec::len).unwrap_or(0);
    let other = inputs.get(2).map(Vec::len).unwrap_or(0);
    let mut taken_grad = vec![0.0; taken];
    let mut other_grad = vec![0.0; other];

    for index in 0..count {
        let condition = super::eval_act::broadcast_at(
            inputs.get(1).map(Vec::as_slice).unwrap_or(&[]),
            shapes.get(1).map(Vec::as_slice).unwrap_or(&[]),
            &out,
            index,
        );
        let slot = if condition != 0.0 { 0 } else { 2 };
        let local = broadcast_offset(
            shapes.get(slot).map(Vec::as_slice).unwrap_or(&[]),
            &out,
            index,
        );

        let gradient = seed.get(index).copied().unwrap_or(0.0);
        if slot == 0 {
            if let Some(value) = taken_grad.get_mut(local) {
                *value += gradient;
            }
        } else if let Some(value) = other_grad.get_mut(local) {
            *value += gradient;
        }
    }

    vec![taken_grad, Vec::new(), other_grad]
}

fn unary_vjp(inputs: &[Vec<f64>], seed: &[f64], op: impl Fn(f64, f64) -> f64) -> Vec<Vec<f64>> {
    let (input, _) = pair(inputs);
    vec![
        input
            .iter()
            .zip(seed)
            .map(|(x, gradient)| op(*x, *gradient))
            .collect(),
    ]
}

/// Batched `torch.matmul` VJP; broadcast batch axes and projected rank-1 axes reduce.
fn matmul_vjp(inputs: &[Vec<f64>], shapes: &[Vec<usize>], seed: &[f64]) -> Option<Vec<Vec<f64>>> {
    let geometry = MatmulGeometry::new(shapes)?;
    let (left_input, right_input) = pair(inputs);

    if !geometry.fits(left_input.len(), right_input.len()) {
        return None;
    }

    let (rows, k, n) = (geometry.rows, geometry.depth, geometry.columns);
    let mut da = vec![0.0f64; left_input.len()];
    let mut db = vec![0.0f64; right_input.len()];

    for batch in 0..geometry.batch_count() {
        let (a_offset, b_offset) = geometry.offsets(batch);
        for i in 0..rows {
            for j in 0..n {
                let gradient = seed.get((batch * rows + i) * n + j).copied().unwrap_or(0.0);
                for term in 0..k {
                    let a_index = a_offset + i * k + term;
                    let b_index = b_offset + term * n + j;
                    da[a_index] += gradient * right_input[b_index];
                    db[b_index] += gradient * left_input[a_index];
                }
            }
        }
    }

    Some(vec![da, db])
}

fn logistic_f64(gap: f64) -> f64 {
    if gap < 0.0 {
        let exp = gap.exp();
        exp / (1.0 + exp)
    } else {
        1.0 / (1.0 + (-gap).exp())
    }
}

fn extremum_grad(left: f64, right: f64, grad: f64, maximum: bool) -> (f64, f64) {
    if left.is_nan() || right.is_nan() {
        return (grad, grad);
    }
    if left == right {
        return (grad * 0.5, grad * 0.5);
    }

    let left_wins = if maximum { left > right } else { left < right };
    if left_wins { (grad, 0.0) } else { (0.0, grad) }
}

fn broadcast_vjp(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    op: impl Fn(f64, f64, f64) -> (f64, f64),
) -> Vec<Vec<f64>> {
    let (left, right) = pair(inputs);
    let mut da = vec![0.0f64; left.len()];
    let mut db = vec![0.0f64; right.len()];

    for_each_broadcast(shapes, |index, li, ri| {
        let gradient = seed.get(index).copied().unwrap_or(0.0);
        let (ga, gb) = op(left[li], right[ri], gradient);
        da[li] += ga;
        db[ri] += gb;
    });

    vec![da, db]
}

fn pow_broadcast_vjp(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    op: impl Fn(f64, f64, f64) -> (f64, f64),
) -> Vec<Vec<f64>> {
    let (left, right) = pair(inputs);
    let mut da = vec![0.0; left.len()];
    let mut db = vec![0.0; right.len()];
    let mut seen_a = vec![false; left.len()];

    for_each_broadcast(shapes, |index, li, ri| {
        let (ga, gb) = op(left[li], right[ri], seed.get(index).copied().unwrap_or(0.0));

        if seen_a[li] {
            da[li] += ga;
        } else {
            da[li] = ga;
            seen_a[li] = true;
        }
        db[ri] += gb;
    });

    vec![da, db]
}
