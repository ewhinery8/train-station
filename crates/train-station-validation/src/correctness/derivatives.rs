//! Independent directional checks and unused-versus-zero gradient rules.

use super::ComparisonPolicy;
use crate::ValidationError;
#[cfg(test)]
use crate::worker::{EncodedTensor, GradSlot};

const FD_SCALES: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
const F32_EPS: f64 = 1.1920929e-7;

/// Inner product of two packed f32 buffers.
pub fn directional_inner(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| *left as f64 * *right as f64)
        .sum()
}

/// True when an unused slot is not treated as a numeric zero tensor.
#[cfg(test)]
pub fn unused_is_distinct_from_zero(unused: &GradSlot, zero: &EncodedTensor) -> bool {
    matches!(unused, GradSlot::Unused) && super::is_all_zero(zero)
}

/// Broadcast-sum VJP of `gy` onto `input_shape` (right-aligned ones).
#[cfg(test)]
pub fn vjp_broadcast_sum(gy: &[f32], gy_shape: &[usize], input_shape: &[usize]) -> Vec<f32> {
    let out_rank = gy_shape.len();
    let mut reduced = gy.to_vec();
    let mut current = gy_shape.to_vec();
    let pad = out_rank.saturating_sub(input_shape.len());

    for axis in 0..out_rank {
        let in_dim = if axis < pad {
            1
        } else {
            input_shape[axis - pad]
        };
        if current[axis] != in_dim && in_dim == 1 {
            reduced = sum_axis(&reduced, &current, axis);
            current[axis] = 1;
        }
    }

    squeeze_leading_ones(&reduced, &current, input_shape)
}

/// Centered directional finite difference versus an analytic directional derivative.
///
/// Perturbed forwards are supplied by `forward`; they must not use a VJP.
pub fn finite_difference_accepts(
    analytic: f64,
    forwards: &[(f64, f32, f32)],
    policy: ComparisonPolicy,
) -> Result<bool, ValidationError> {
    if forwards.len() < 2 {
        return Err(ValidationError::setup(
            "finite difference needs at least two scales",
        ));
    }

    let mut accepted = Vec::new();
    for (step, plus, minus) in forwards {
        if *step == 0.0 {
            return Err(ValidationError::setup("finite-difference step is zero"));
        }

        let numeric = (*plus as f64 - *minus as f64) / (2.0 * *step);
        let abs = (numeric - analytic).abs();
        let tol = policy.atol() + policy.rtol() * analytic.abs();
        accepted.push(abs <= tol);
    }

    Ok(accepted.windows(2).any(|pair| pair[0] && pair[1]))
}

/// Proposed F32 starting scale: `cbrt(eps) * (1 + ||x||) / max(||u||, 1)`.
#[inline]
pub fn f32_step_scale(x_norm: f64, u_norm: f64) -> f64 {
    F32_EPS.cbrt() * (1.0 + x_norm) / u_norm.max(1.0)
}

#[inline]
pub const fn fd_scales() -> [f64; 5] {
    FD_SCALES
}

pub fn packed_norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|value| *value as f64 * *value as f64)
        .sum::<f64>()
        .sqrt()
}

pub fn add_scaled(base: &[f32], direction: &[f32], step: f64) -> Vec<f32> {
    base.iter()
        .zip(direction)
        .map(|(value, unit)| (*value as f64 + step * *unit as f64) as f32)
        .collect()
}

/// Independent directions for one input: e0, ones, nonuniform, and e_{n-1}.
pub fn independent_directions(len: usize) -> Vec<Vec<f32>> {
    if len == 0 {
        return Vec::new();
    }

    let mut e0 = vec![0.0f32; len];
    e0[0] = 1.0;
    let ones = vec![1.0f32; len];
    let pattern = [1.0f32, -1.0, 0.5, -0.25];
    let nonuniform: Vec<f32> = (0..len)
        .map(|index| pattern[index % pattern.len()])
        .collect();

    let mut dirs = vec![e0, ones, nonuniform];
    if len > 1 {
        let mut last = vec![0.0f32; len];
        last[len - 1] = 1.0;
        dirs.push(last);
    }

    dirs
}

#[cfg(test)]
pub fn encoded_f32(shape: Vec<u64>, values: &[f32]) -> EncodedTensor {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    EncodedTensor::new(shape, bytes)
}

#[cfg(test)]
fn sum_axis(values: &[f32], shape: &[usize], axis: usize) -> Vec<f32> {
    let stride_after: usize = shape[axis + 1..].iter().product();
    let stride_axis = shape[axis] * stride_after;
    let outer: usize = shape[..axis].iter().product();
    let mut out = vec![0.0f32; values.len() / shape[axis].max(1)];

    if shape[axis] == 0 {
        return out;
    }

    for outer_i in 0..outer {
        for inner in 0..stride_after {
            let mut acc = 0.0f32;
            for k in 0..shape[axis] {
                acc += values[outer_i * stride_axis + k * stride_after + inner];
            }
            out[outer_i * stride_after + inner] = acc;
        }
    }

    out
}

#[cfg(test)]
fn squeeze_leading_ones(values: &[f32], current: &[usize], input_shape: &[usize]) -> Vec<f32> {
    if current == input_shape {
        return values.to_vec();
    }
    let want: usize = input_shape.iter().product();
    if values.len() == want {
        return values.to_vec();
    }
    values.iter().copied().take(want).collect()
}

#[cfg(test)]
mod tests;
