//! Independent centered two-pass normalization and class-index loss formulas.
use crate::contract::{CrossEntropyWords, NormalizationWords};
use crate::correctness::oracle::ddouble::{DoubleDouble, sum_dd};
use crate::correctness::oracle::eval::OracleValues;
use crate::correctness::oracle::types::SignedZeroRule;

pub(super) fn forward(
    family: &str,
    (inputs, shapes): (&[Vec<f64>], &[Vec<usize>]),
    attributes: &[u8],
) -> Option<OracleValues> {
    let family = family.strip_suffix("_primitives").unwrap_or(family);
    if family == "scaled_dot_product_attention" {
        return super::training_attention::forward(inputs, shapes, attributes);
    }

    let values = if family == "cross_entropy" {
        entropy((inputs, shapes), attributes, None)?.0
    } else {
        normalization(family, (inputs, shapes), (attributes, None))?.0
    };

    // DD is an independent formula crosscheck, not certificate authority. This
    // diagnostic scale supports the existing smooth-point Richardson comparison;
    // training_bounds owns the outward accuracy/class proof and uncertainty.
    // No global ULP or 64-epsilon enclosure is asserted for this point estimate.
    let uncertainty = values
        .iter()
        .map(|value| {
            if *value == 0.0 || !value.is_finite() {
                0.0
            } else {
                value.abs() * 64.0 * f64::EPSILON
            }
        })
        .collect();

    Some(OracleValues {
        abs_sums: vec![],
        depths: vec![],
        uncertainty,
        values,
        exactness: "training_two_pass_double_double_estimate",
        signed_zeros: SignedZeroRule::Ignore,
        bool_bytes: None,
    })
}

pub(super) fn vjp(
    family: &str,
    (inputs, shapes): (&[Vec<f64>], &[Vec<usize>]),
    (attributes, seed): (&[u8], &[f64]),
) -> Option<Vec<Vec<f64>>> {
    let family = family.strip_suffix("_primitives").unwrap_or(family);
    if family == "scaled_dot_product_attention" {
        return super::training_attention::vjp((inputs, shapes), attributes, seed);
    }

    if family == "cross_entropy" {
        entropy((inputs, shapes), attributes, Some(seed)).map(|result| result.1)
    } else {
        normalization(family, (inputs, shapes), (attributes, Some(seed))).map(|result| result.1)
    }
}

fn normalization(
    family: &str,
    (inputs, shapes): (&[Vec<f64>], &[Vec<usize>]),
    (attributes, seed): (&[u8], Option<&[f64]>),
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let words = NormalizationWords::decode(attributes).ok()?.0;
    let shape = shapes.first()?;
    let rank = usize::try_from(words[0]).ok()?;

    if rank == 0 || rank > shape.len() {
        return None;
    }

    let extent: usize = shape[shape.len() - rank..].iter().product();
    let rows: usize = shape[..shape.len() - rank].iter().product();
    let source = inputs.first()?;
    let weight = (words[1] & 1 != 0).then(|| inputs.get(1)).flatten();
    let bias = (words[1] & 2 != 0)
        .then(|| inputs.get(1 + usize::from(weight.is_some())))
        .flatten();
    let epsilon = f64::from_bits(words[2]);
    let layer = family == "layer_norm";

    let mut values = vec![0.0; source.len()];
    let mut gradients: Vec<_> = inputs.iter().map(|input| vec![0.0; input.len()]).collect();

    for row in 0..rows {
        let lane = &source[row * extent..(row + 1) * extent];
        let mean = if layer {
            sum_dd(lane).div_f64(extent as f64)
        } else {
            DoubleDouble::zero()
        };

        let centered: Vec<_> = lane
            .iter()
            .map(|&value| {
                if value.is_finite() {
                    DoubleDouble::from_f64(value).sub(mean).value()
                } else {
                    value - mean.value()
                }
            })
            .collect();
        let squares: Vec<_> = centered.iter().map(|value| value * value).collect();
        let rstd = 1.0 / (ieee_or_dd_sum(&squares) / extent as f64 + epsilon).sqrt();
        let unit: Vec<_> = centered.iter().map(|value| value * rstd).collect();

        for column in 0..extent {
            let index = row * extent + column;
            let mut value = unit[column];
            if let Some(weight) = weight {
                value *= weight[column];
            }
            if let Some(bias) = bias {
                value += bias[column];
            }
            values[index] = value;
        }

        if let Some(seed) = seed {
            let weighted: Vec<_> = (0..extent)
                .map(|column| {
                    seed[row * extent + column] * weight.map_or(1.0, |weight| weight[column])
                })
                .collect();
            let mean_seed = if layer {
                ieee_or_dd_sum(&weighted) / extent as f64
            } else {
                0.0
            };

            let products: Vec<_> = weighted
                .iter()
                .zip(&unit)
                .map(|(seed, unit)| seed * unit)
                .collect();
            let mean_product = ieee_or_dd_sum(&products) / extent as f64;

            for column in 0..extent {
                let index = row * extent + column;
                gradients[0][index] =
                    (weighted[column] - mean_seed - unit[column] * mean_product) * rstd;
                if weight.is_some() {
                    gradients[1][column] += seed[index] * unit[column];
                }
                if bias.is_some() {
                    gradients[1 + usize::from(weight.is_some())][column] += seed[index];
                }
            }
        }
    }

    Some((values, gradients))
}

fn entropy(
    (inputs, shapes): (&[Vec<f64>], &[Vec<usize>]),
    attributes: &[u8],
    seed: Option<&[f64]>,
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    if super::cross_entropy_forms::is_extended(shapes, inputs.len()) {
        let point = super::cross_entropy_forms::point(inputs, shapes, (words, seed))?;
        return Some((point.output, point.gradients));
    }

    let shape = shapes.first()?;
    let classes = *shape.get(usize::from(shape.len() > 1))?;
    let source = inputs.first()?;
    let target = inputs.get(1)?;
    let rows = target.len();
    let spatial: usize = if shape.len() > 2 {
        shape[2..].iter().product()
    } else {
        1
    };
    let address =
        |row: usize, class: usize| (row / spatial * classes + class) * spatial + row % spatial;
    let ignored = words[1] as i64;
    let smoothing = f64::from_bits(words[2]);
    let smoothing = if smoothing > 0.0 { smoothing } else { 0.0 };

    let valid = target
        .iter()
        .filter(|&&target| target as i64 != ignored)
        .count();

    let mut losses = vec![0.0; rows];
    let mut gradient = vec![0.0; source.len()];

    for row in 0..rows {
        let values: Vec<_> = (0..classes)
            .map(|class| source[address(row, class)])
            .collect();
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let normalizable = maximum.is_finite() && values.iter().all(|value| !value.is_nan());
        if target[row] as i64 == ignored {
            if !normalizable {
                for class in 0..classes {
                    gradient[address(row, class)] = f64::NAN;
                }
            }
            continue;
        }

        let class = usize::try_from(target[row] as i64).ok()?;
        if class >= classes {
            return None;
        }

        let exponentials: Vec<_> = values.iter().map(|value| (value - maximum).exp()).collect();
        let denominator = sum_dd(&exponentials).value();
        let logged: Vec<_> = values
            .iter()
            .map(|value| (value - maximum) - denominator.ln())
            .collect();

        losses[row] = if smoothing == 0.0 {
            -logged[class]
        } else {
            -(1.0 - smoothing) * logged[class]
                - smoothing / classes as f64 * sum_dd(&logged).value()
        };

        if let Some(seed) = seed {
            let scale = seed[if words[0] == 0 { row } else { 0 }]
                / if words[0] == 1 { valid as f64 } else { 1.0 };
            for column in 0..classes {
                let probability = exponentials[column] / denominator;
                let expected = smoothing / classes as f64
                    + if column == class {
                        1.0 - smoothing
                    } else {
                        0.0
                    };
                gradient[address(row, column)] = if !scale.is_finite() {
                    if smoothing > 0.0 || scale.is_nan() || column == class || probability == 0.0 {
                        f64::NAN
                    } else {
                        f64::INFINITY.copysign(scale)
                    }
                } else {
                    (probability - expected) * scale
                };
            }
        }
    }

    let loss = if words[0] == 0 {
        losses
    } else {
        vec![sum_dd(&losses).value() / if words[0] == 1 { valid as f64 } else { 1.0 }]
    };

    Some((loss, vec![gradient, vec![0.0; target.len()]]))
}

/// EFT has finite-operand preconditions. Nonfinite classes use IEEE algebra first.
fn ieee_or_dd_sum(values: &[f64]) -> f64 {
    let positive = values.contains(&f64::INFINITY);
    let negative = values.contains(&f64::NEG_INFINITY);
    if values.iter().any(|value| value.is_nan()) || (positive && negative) {
        f64::NAN
    } else if positive {
        f64::INFINITY
    } else if negative {
        f64::NEG_INFINITY
    } else {
        sum_dd(values).value()
    }
}
