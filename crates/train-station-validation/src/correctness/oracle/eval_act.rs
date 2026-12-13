//! F64 formulas for activations, clamp, softmax, and where.

use crate::correctness::oracle::eval::OracleValues;
use crate::correctness::oracle::types::SignedZeroRule;

#[cfg(test)]
mod tests;

pub(super) fn relu_f64(value: f64) -> f64 {
    if value.is_nan() || value >= 0.0 {
        value
    } else {
        0.0
    }
}

pub(super) fn leaky_f64(value: f64, slope: f64) -> f64 {
    if value.is_nan() || value > 0.0 {
        value
    } else {
        value * slope
    }
}

/// `1 / (1 + e^-z)` without cancellation for either sign.
pub(crate) fn sigmoid_f64(value: f64) -> f64 {
    if value.is_nan() {
        value
    } else if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

pub(crate) fn silu_f64(value: f64) -> f64 {
    if value.is_nan() {
        value
    } else if value >= 0.0 {
        value / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        value * exp / (1.0 + exp)
    }
}

/// Lower-tail-safe GELU oracle.
///
/// `Erf`: `x Phi(x)` with `Phi(x) = erfc(-x / sqrt2) / 2`, so the negative tail is a
/// relative-accuracy `erfc` and never `1 + erf(x / sqrt2)`. `Tanh`: `x sigma(2u)` with the
/// stable logistic, and `sech²(u) = 4 / (e^u + e^-u)²` for the slope. The kernel's own
/// pieces (an in-crate exp series, a Maclaurin series and a Chebyshev-fitted Mills ratio)
/// share none of this code, and the host libm replaces them here.
///
/// Both attributes stay checked against 60-digit `Decimal` rows in `gelu_tests/`.
pub(super) fn gelu_values(inputs: &[Vec<f64>], attributes: &[u8]) -> OracleValues {
    let tanh = attributes.first().copied() == Some(1);
    super::eval::unary_estimate(
        inputs,
        move |value| {
            if tanh {
                gelu_tanh_f64(value)
            } else {
                gelu_erf_f64(value)
            }
        },
        "f64_gelu_estimate",
    )
}

/// Exact F32 rounding where an F64 enclosure loses the positive quadratic correction.
pub(super) fn tiny_activation_rounding(family: &str, input: f32) -> Option<f32> {
    if !matches!(family, "silu" | "gelu") {
        return None;
    }

    let bits = input.to_bits();
    let magnitude = bits & 0x7fff_ffff;

    if magnitude >= 0x0100_0000 {
        return None;
    }

    // For 0 < |x| < 2^-125, both functions are x/2 + delta, with
    // 0 < delta < x^2 < 2^-250. Their F32 inputs are integer multiples of
    // 2^-149: x/2 is representable or an exact midpoint. Delta cannot reach
    // the next midpoint and moves every tie strictly toward +infinity.
    // SiLU follows from 0 < sigma'(x) <= 1/4; GELU from 0 < Phi'(x) < 1.
    let half = (magnitude >> 1) + u32::from(bits >> 31 == 0 && magnitude & 1 != 0);
    let rounded = f32::from_bits((bits & 0x8000_0000) | half);

    Some(if family == "gelu" && rounded == 0.0 {
        0.0
    } else {
        rounded
    })
}

/// `seed * d gelu / dx` in f64.
pub(super) fn gelu_grad_f64(value: f64, seed: f64, tanh: bool) -> f64 {
    if tanh {
        gelu_tanh_grad_f64(value, seed)
    } else {
        gelu_erf_grad_f64(value, seed)
    }
}

fn normal_cdf(value: f64) -> f64 {
    0.5 * super::eval::libm_erfc(-value * std::f64::consts::FRAC_1_SQRT_2)
}

fn normal_density(value: f64) -> f64 {
    (-0.5 * value * value).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

pub(crate) fn gelu_erf_f64(value: f64) -> f64 {
    value * normal_cdf(value)
}

pub(crate) fn gelu_erf_grad_f64(value: f64, seed: f64) -> f64 {
    seed * (normal_cdf(value) + value * normal_density(value))
}

/// `u = sqrt(2/pi) (x + 0.044715 x³)`, the argument of PyTorch's `tanh` approximation.
fn gelu_tanh_argument(value: f64) -> f64 {
    let beta = (2.0 / std::f64::consts::PI).sqrt();
    beta * (value + 0.044_715 * value * value * value)
}

pub(crate) fn gelu_tanh_f64(value: f64) -> f64 {
    value * sigmoid_f64(2.0 * gelu_tanh_argument(value))
}

pub(crate) fn gelu_tanh_grad_f64(value: f64, seed: f64) -> f64 {
    let beta = (2.0 / std::f64::consts::PI).sqrt();
    let argument = gelu_tanh_argument(value);
    let left = sigmoid_f64(2.0 * argument);
    let exponentials = argument.exp() + (-argument).exp();
    let sech_squared = 4.0 / (exponentials * exponentials);
    // A saturated `sech²` (exactly 0 in f64) leaves the limiting slope, as the contract states:
    // `x = ±Inf` has slope 1 / 0 rather than `Inf * 0`.
    let right = if sech_squared == 0.0 {
        0.0
    } else {
        0.5 * value * sech_squared * beta * (1.0 + 3.0 * 0.044_715 * value * value)
    };
    seed * (left + right)
}

pub(super) fn clamp_values(inputs: &[Vec<f64>], attributes: &[u8]) -> OracleValues {
    let (min, max) = clamp_pair(attributes);
    super::eval::unary(
        inputs,
        move |value| {
            // ATen's scalar clamp: a NaN bound fills NaN, and strictly reversed bounds give `max`.
            if min.is_nan() || max.is_nan() {
                f64::NAN
            } else if value.is_nan() {
                value
            } else if min > max {
                max
            } else if value < min {
                min
            } else if value > max {
                max
            } else {
                value
            }
        },
        "clamp_exact",
    )
}

/// The bounds of a `clamp` attribute: two f32 values (8 bytes) or two f64 values (16 bytes), and
/// an optional side byte (1 `clamp_min`, 2 `clamp_max`) whose other bound is open, the infinity
/// that never binds.
pub(crate) fn clamp_pair(attributes: &[u8]) -> (f64, f64) {
    let (min, max) = if attributes.len() >= 16 {
        let word =
            |at: usize| f64::from_le_bytes(attributes[at..at + 8].try_into().expect("8 bytes"));
        (word(0), word(8))
    } else {
        let min = super::eval::attribute_f32(attributes);
        let max = match attributes.get(4..8) {
            Some(bytes) => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
            None => min,
        };
        (min, max)
    };

    match clamp_side(attributes) {
        Some(1) => (min, f64::INFINITY),
        Some(2) => (f64::NEG_INFINITY, max),
        _ => (min, max),
    }
}

/// The side byte of a `clamp` attribute, after its 8 or 16 bound bytes.
fn clamp_side(attributes: &[u8]) -> Option<u8> {
    let bound_bytes = if attributes.len() >= 16 { 16 } else { 8 };

    attributes.get(bound_bytes).copied()
}

/// Whether the gradient of `clamp` passes the seed at `x`: strictly between both bounds, or
/// strictly on the kept side of a one-sided clamp (so an infinity on the kept side passes, as
/// ATen's `clamp_min`/`clamp_max` backward). NaN input and NaN bounds fail the compare.
pub(crate) fn clamp_passes(x: f64, (min, max): (f64, f64), attributes: &[u8]) -> bool {
    match clamp_side(attributes) {
        Some(1) => x > min,
        Some(2) => x < max,
        _ => x > min && x < max,
    }
}

pub(super) fn softmax_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> OracleValues {
    let values = super::eval::first(inputs);
    let shape = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let axis = softmax_dim(attributes, shape.len());
    let computed = softmax_rows(values, shape, axis);
    let extent = softmax_extent(shape, axis, values.len());
    let depth = train_station::canonical_sum_depth(extent);
    let abs_sums = softmax_abs_sums(values, shape, axis, computed.len());
    let count = abs_sums.len();

    OracleValues {
        values: computed,
        abs_sums,
        depths: vec![depth; count],
        uncertainty: vec![0.0; count],
        exactness: "f64_softmax_bound",
        signed_zeros: SignedZeroRule::Ignore,
        bool_bytes: None,
    }
}

fn softmax_extent(shape: &[usize], axis: usize, count: usize) -> usize {
    if shape.is_empty() {
        count.max(1)
    } else {
        shape.get(axis).copied().unwrap_or(1)
    }
}

fn softmax_abs_sums(values: &[f64], shape: &[usize], axis: usize, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let extent = softmax_extent(shape, axis, values.len());
    let mut sums = vec![0.0; count];

    if shape.is_empty() {
        let abs = softmax_abs_sum(values);
        sums.fill(abs);
        return sums;
    }

    let rows = count / extent.max(1);

    for row in 0..rows {
        let mut lane = Vec::with_capacity(extent);
        for index in 0..extent {
            lane.push(values[softmax_index(shape, axis, row, index)]);
        }

        let abs = softmax_abs_sum(&lane);

        for index in 0..extent {
            sums[softmax_index(shape, axis, row, index)] = abs;
        }
    }

    sums
}

fn softmax_abs_sum(values: &[f64]) -> f64 {
    if values.is_empty()
        || values.iter().any(|value| value.is_nan())
        || values.contains(&f64::INFINITY)
        || values.iter().all(|value| *value == f64::NEG_INFINITY)
    {
        return 0.0;
    }

    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    values.iter().map(|value| (value - max).exp().abs()).sum()
}

pub(super) fn softmax_dim(attributes: &[u8], rank: usize) -> usize {
    let dim = if attributes.len() >= 8 {
        i64::from_le_bytes(attributes[..8].try_into().unwrap_or([0; 8]))
    } else {
        -1
    };
    let rank = rank.max(1) as i64;
    let wrapped = if dim < 0 { dim + rank } else { dim };
    wrapped.max(0) as usize
}

pub(super) fn softmax_rows(values: &[f64], shape: &[usize], axis: usize) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    if shape.is_empty() {
        return vec![softmax_row(values).into_iter().next().unwrap_or(f64::NAN)];
    }

    let extent = *shape.get(axis).unwrap_or(&1);
    let rows = shape
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, dim)| *dim)
        .product::<usize>();

    let mut out = vec![0.0; values.len()];

    for row in 0..rows {
        let mut lane = Vec::with_capacity(extent);
        for index in 0..extent {
            lane.push(values[softmax_index(shape, axis, row, index)]);
        }

        let result = softmax_row(&lane);
        for (index, value) in result.into_iter().enumerate() {
            out[softmax_index(shape, axis, row, index)] = value;
        }
    }

    out
}

pub(super) fn softmax_row(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    if values.iter().any(|value| value.is_nan())
        || values.contains(&f64::INFINITY)
        || values.iter().all(|value| *value == f64::NEG_INFINITY)
    {
        return vec![f64::NAN; values.len()];
    }

    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    let mut shifted = Vec::with_capacity(values.len());

    for value in values {
        let term = (value - max).exp();
        shifted.push(term);
        sum += term;
    }

    shifted.into_iter().map(|term| term / sum).collect()
}

pub(super) fn softmax_index(shape: &[usize], axis: usize, row: usize, along: usize) -> usize {
    let mut rest = row;
    let mut coords = vec![0; shape.len()];

    for index in (0..shape.len()).rev() {
        if index == axis {
            coords[index] = along;
            continue;
        }
        let dim = shape[index].max(1);
        coords[index] = rest % dim;
        rest /= dim;
    }

    let mut flat = 0usize;
    let mut stride = 1usize;

    for index in (0..shape.len()).rev() {
        flat += coords[index] * stride;
        stride *= shape[index].max(1);
    }

    flat
}

pub(super) fn where_values(inputs: &[Vec<f64>], shapes: &[Vec<usize>]) -> OracleValues {
    let out = super::eval_broadcast::broadcast_shape(shapes);
    let count = if out.is_empty() {
        1
    } else {
        out.iter().product()
    };

    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let condition = broadcast_at(
            inputs.get(1).map(Vec::as_slice).unwrap_or(&[]),
            shapes.get(1).map(Vec::as_slice).unwrap_or(&[]),
            &out,
            index,
        );

        let chosen = if condition != 0.0 { 0 } else { 2 };
        values.push(broadcast_at(
            inputs.get(chosen).map(Vec::as_slice).unwrap_or(&[]),
            shapes.get(chosen).map(Vec::as_slice).unwrap_or(&[]),
            &out,
            index,
        ));
    }

    super::eval::exact(values, "where_selection")
}

pub(super) fn broadcast_at(values: &[f64], shape: &[usize], out: &[usize], index: usize) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if out.is_empty() || shape.is_empty() {
        return values[0];
    }

    values
        .get(super::eval_broadcast::broadcast_offset(shape, out, index))
        .copied()
        .unwrap_or(0.0)
}
