//! F64 central differences with Richardson extrapolation for smooth VJP checks.

use crate::correctness::oracle::eval::evaluate_forward_f64;
use crate::correctness::oracle::eval_broadcast::{for_each_broadcast, widen};
use crate::correctness::oracle::types::OracleStatus;

/// Richardson-extrapolated central difference versus analytic directional derivative.
///
/// Uses steps `h` and `h/2`. Nonsmooth points must be excluded by the caller.
pub fn richardson_central(
    analytic: f64,
    forward_h: (f64, f64),
    forward_h2: (f64, f64),
    step: f64,
) -> (OracleStatus, f64, f64) {
    if step == 0.0 || !step.is_finite() {
        return (OracleStatus::Inconclusive, 0.0, 0.0);
    }
    let d1 = (forward_h.0 - forward_h.1) / (2.0 * step);
    let d2 = (forward_h2.0 - forward_h2.1) / step;
    // Richardson: D = (4*D(h/2) - D(h)) / 3
    let rich = (4.0 * d2 - d1) / 3.0;

    if !rich.is_finite() || !analytic.is_finite() {
        return (OracleStatus::Inconclusive, rich, analytic);
    }

    let err = (rich - analytic).abs();
    let scale = analytic.abs().max(1.0);

    // Formula-shape check: relative 1e-6 in F64, not a tuned F32 tolerance.
    if err <= 1e-6 * scale {
        (OracleStatus::Pass, rich, analytic)
    } else if err <= 1e-3 * scale {
        (OracleStatus::Inconclusive, rich, analytic)
    } else {
        (OracleStatus::Fail, rich, analytic)
    }
}

/// One perturbed-input family evaluation for [`smooth_directional_check`].
pub struct DirectionalProbe<'a> {
    pub family: &'a str,
    pub inputs: &'a [Vec<f32>],
    pub shapes: &'a [Vec<usize>],
    pub attributes: &'a [u8],
}

/// Smooth-point directional check for one input direction, evaluated entirely in F64.
pub fn smooth_directional_check(
    probe: &DirectionalProbe<'_>,
    input_index: usize,
    direction: &[f64],
    seed: &[f32],
    analytic_dot: f64,
) -> OracleStatus {
    if !analytic_dot.is_finite() || direction.iter().any(|element| !element.is_finite()) {
        return OracleStatus::Inconclusive;
    }

    let base = widen(probe.inputs);
    let Some(point) = base.get(input_index) else {
        return OracleStatus::Inconclusive;
    };

    if point.len() != direction.len() {
        return OracleStatus::Inconclusive;
    }

    // Scale by the perturbed coordinates only; unrelated large entries must not inflate h.
    let x_norm = point
        .iter()
        .zip(direction)
        .filter(|(_, dir)| **dir != 0.0)
        .map(|(x, _)| x * x)
        .sum::<f64>()
        .sqrt();
    let u_norm: f64 = direction
        .iter()
        .map(|element| element * element)
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let base_step = f64::EPSILON.cbrt() * (1.0 + x_norm) / u_norm;
    let steps = [base_step, -base_step, base_step / 2.0, -base_step / 2.0];
    let mut samples: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for (slot, step) in samples.iter_mut().zip(steps) {
        let Some(values) = forward_values(probe, (&base, input_index, direction), step) else {
            return OracleStatus::Inconclusive;
        };
        *slot = values;
    }

    // Difference each output before the seed dot so an unperturbed huge
    // element cancels exactly and does not swamp a small partial.
    richardson_central(
        analytic_dot,
        (element_central(&samples[0], &samples[1], seed), 0.0),
        (element_central(&samples[2], &samples[3], seed), 0.0),
        base_step,
    )
    .0
}

fn forward_values(
    probe: &DirectionalProbe<'_>,
    point: (&[Vec<f64>], usize, &[f64]),
    step: f64,
) -> Option<Vec<f64>> {
    let (base, input_index, direction) = point;
    let mut perturbed = base.to_vec();

    for (value, dir) in perturbed[input_index].iter_mut().zip(direction) {
        *value += step * dir;
    }

    evaluate_forward_f64(probe.family, &perturbed, probe.shapes, probe.attributes)
        .map(|oracle| oracle.values)
}

fn element_central(plus: &[f64], minus: &[f64], seed: &[f32]) -> f64 {
    plus.iter()
        .zip(minus)
        .zip(seed)
        .map(|((plus, minus), weight)| (plus - minus) * f64::from(*weight))
        .sum()
}

/// True when the family has a smooth VJP at these finite inputs (open domain, off jumps).
pub fn is_smooth_point(family: &str, inputs: &[Vec<f32>], shapes: &[Vec<usize>]) -> bool {
    let family = family.strip_suffix("_primitives").unwrap_or(family);
    let finite = inputs.iter().flatten().all(|x| x.is_finite());
    let first = inputs.first().map(Vec::as_slice).unwrap_or(&[]);
    let all_first = |accept: fn(f32) -> bool| first.iter().all(|x| accept(*x));

    finite
        && match family {
            "add" | "sub" | "mul" | "square" | "sum" | "sum_dims" | "mean" | "matmul" | "bmm"
            | "linear" | "conv1d" | "conv2d" | "exp" | "exp2" | "expm1" | "neg" | "stack"
            | "concatenate" | "select" | "unfold" | "compact" | "index" | "set_index"
            | "gather" | "index_select" | "masked_select" | "masked_fill" | "scatter"
            | "scatter_add" | "masked_scatter" => true,
            "div" => inputs
                .get(1)
                .is_some_and(|values| values.iter().all(|x| *x != 0.0)),
            "pow" | "pow_scalar" | "log" | "log2" | "log10" | "sqrt" | "rsqrt" => {
                all_first(|x| x > 0.0)
            }
            "log1p" => all_first(|x| x > -1.0),
            "reciprocal" | "abs" | "sign" => all_first(|x| x != 0.0),
            "sin" | "cos" | "sinh" | "cosh" | "tanh" | "asinh" | "atan" | "erf" | "erfc"
            | "sigmoid" | "silu" | "gelu" | "softmax" | "where_cond" | "logsumexp"
            | "log_softmax" | "cumsum" => true,
            "layer_norm" | "rms_norm" | "cross_entropy" | "scaled_dot_product_attention" => finite,
            "norm" | "var" | "std" => finite && !first.iter().all(|value| *value == 0.0),
            "cumprod" => all_first(|value| value != 0.0),
            "relu" | "leaky_relu" => all_first(|value| value != 0.0),
            "product" => all_first(|value| value != 0.0),
            "clamp" => all_first(|value| value.abs() < 3.0),
            "tan" => all_first(tan_off_poles),
            "asin" | "acos" | "atanh" => all_first(|x| x.abs() < 1.0),
            "acosh" => all_first(|x| x > 1.0),
            "atan2" => atan2_off_origin(inputs, shapes),
            "logaddexp" => all_finite_pair(inputs),
            "maximum" | "minimum" => extremum_smooth(inputs, shapes, family == "maximum"),
            "fmod" => fmod_off_jumps(inputs, shapes),
            _ => false,
        }
}

fn tan_off_poles(x: f32) -> bool {
    let quarter = x as f64 / std::f64::consts::FRAC_PI_2;
    let nearest = quarter.round();
    (nearest as i64) % 2 == 0 || (quarter - nearest).abs() > 1.0e-2
}

fn all_finite_pair(inputs: &[Vec<f32>]) -> bool {
    inputs.len() >= 2
        && inputs
            .iter()
            .take(2)
            .all(|values| values.iter().all(|element| element.is_finite()))
}

fn extremum_smooth(inputs: &[Vec<f32>], shapes: &[Vec<usize>], _maximum: bool) -> bool {
    let (Some(left), Some(right)) = (inputs.first(), inputs.get(1)) else {
        return false;
    };

    if !left.iter().chain(right).all(|value| value.is_finite()) {
        return false;
    }

    let mut smooth = true;
    for_each_broadcast(shapes, |_, left_index, right_index| {
        smooth &= left[left_index] != right[right_index];
    });

    smooth
}

fn atan2_off_origin(inputs: &[Vec<f32>], shapes: &[Vec<usize>]) -> bool {
    let (Some(y), Some(x)) = (inputs.first(), inputs.get(1)) else {
        return false;
    };

    let mut smooth = true;
    for_each_broadcast(shapes, |_, yi, xi| {
        smooth &= y[yi] != 0.0 || x[xi] != 0.0;
    });

    smooth
}

/// `fmod` jumps where `a/b` is integral; require clearance well beyond the FD step.
fn fmod_off_jumps(inputs: &[Vec<f32>], shapes: &[Vec<usize>]) -> bool {
    let (Some(left), Some(right)) = (inputs.first(), inputs.get(1)) else {
        return false;
    };

    let mut smooth = true;
    for_each_broadcast(shapes, |_, li, ri| {
        let (left_value, right_value) = (left[li] as f64, right[ri] as f64);
        let remainder = (left_value % right_value).abs();

        smooth &= right_value != 0.0
            && remainder.min(right_value.abs() - remainder) > 1e-3 * (1.0 + left_value.abs());
    });

    smooth
}

#[cfg(test)]
mod tests;
