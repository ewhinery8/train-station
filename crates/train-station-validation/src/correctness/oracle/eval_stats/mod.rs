//! Independent F64 formulas for norm, moments, log-sum-exp, and scans.

pub(in crate::correctness) mod typed_logsumexp;
pub(in crate::correctness) mod typed_moment;
pub(in crate::correctness) mod typed_norm;
pub(in crate::correctness) mod typed_scan;
pub(in crate::correctness) mod typed_softmax;

use train_station::canonical_sum_depth;

use crate::correctness::oracle::ddouble::sum_dd;
use crate::correctness::oracle::eval::{OracleValues, first};
use crate::correctness::oracle::eval_norm::{norm_grad, published_norm};
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::types::SignedZeroRule;

pub(super) fn stats_values(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> OracleValues {
    let shape = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let values = first(inputs);

    if matches!(family, "log_softmax" | "cumsum" | "cumprod") {
        return scan_values(family, values, shape, attributes);
    }

    let (plan_bytes, order, correction) = reduce_header(family, attributes);
    let plan = plan_of(shape, &plan_bytes);
    let mut out = Vec::new();
    let mut abs_sums = Vec::new();
    let mut depths = Vec::new();

    if plan.output_count == 0 {
        return packed(out, abs_sums, depths, "stats_row");
    }

    for row in 0..plan.output_count {
        let lane = gather(values, shape, &plan, row);
        let (value, abs_sum, depth) = reduce_row(family, &lane, order, correction);
        out.push(value);
        abs_sums.push(abs_sum);
        depths.push(depth);
    }

    packed(out, abs_sums, depths, "stats_row")
}

pub(super) fn stats_vjp(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Vec<Vec<f64>> {
    let shape = shapes.first().cloned().unwrap_or_default();
    let values = first(inputs);

    if matches!(family, "log_softmax" | "cumsum" | "cumprod") {
        return vec![scan_grad(family, values, &shape, seed, attributes)];
    }

    let (plan_bytes, order, correction) = reduce_header(family, attributes);
    let plan = plan_of(&shape, &plan_bytes);
    let mut grad = vec![0.0; values.len()];

    if plan.output_count == 0 || plan.reduced_extent == 0 {
        return vec![grad];
    }

    // ATen's absent `dim` (an empty axis list here) and a rank-zero input are one whole-tensor
    // reduction; the encoded axis count is the four bytes after the keepdim flag.
    let whole_tensor = shape.is_empty() || plan_bytes.get(1..5) == Some(&[0, 0, 0, 0][..]);

    for row in 0..plan.output_count {
        let lane = gather(values, &shape, &plan, row);
        let scale = seed.get(row).copied().unwrap_or(0.0);
        let local = row_grad(family, &lane, scale, order, (correction, whole_tensor));
        for (step, value) in local.into_iter().enumerate() {
            let index = place(&shape, &plan, row, step);
            if index < grad.len() {
                grad[index] = value;
            }
        }
    }

    vec![grad]
}

fn reduce_header(family: &str, attributes: &[u8]) -> (Vec<u8>, f64, usize) {
    if family == "norm" {
        let order = super::eval::attribute_f32(attributes);
        let rest = attributes.get(4..).unwrap_or(&[]).to_vec();
        return (rest, order, 0);
    }
    if family == "logsumexp" {
        let options = crate::contract::LogSumExpAttributes::decode(attributes)
            .expect("logsumexp reduction attributes");
        return (options.options().encode(), 0.0, 0);
    }

    let correction = if attributes.len() >= 8 {
        let mut word = [0u8; 8];
        word.copy_from_slice(&attributes[..8]);
        usize::try_from(u64::from_le_bytes(word)).unwrap_or(0)
    } else {
        0
    };
    (attributes.get(8..).unwrap_or(&[]).to_vec(), 0.0, correction)
}

fn reduce_row(family: &str, lane: &[f64], order: f64, correction: usize) -> (f64, f64, u64) {
    let depth = canonical_sum_depth(lane.len());
    if family == "var" || family == "std" {
        return moment(lane, correction, family == "std", depth);
    }
    if family == "logsumexp" {
        let value = log_sum_exp(lane);
        let abs = finite_abs_sum(lane);
        return (value, abs, depth.max(1));
    }

    let value = published_norm(lane, order);
    let abs = finite_abs_sum(lane);
    (value, abs, depth.max(1))
}

/// Bound denominator: a nonfinite lane is classified, not summed into the scale.
fn finite_abs_sum(lane: &[f64]) -> f64 {
    lane.iter()
        .filter(|value| value.is_finite())
        .map(|value| value.abs())
        .sum::<f64>()
        .max(1.0)
}

fn moment(lane: &[f64], correction: usize, take_sqrt: bool, depth: u64) -> (f64, f64, u64) {
    let n = lane.len();
    if n == 0 {
        return (f64::NAN, 0.0, 0);
    }

    let total = sum_dd(lane).value();
    let mean = total / n as f64;
    let squares: Vec<f64> = lane.iter().map(|value| (value - mean).powi(2)).collect();
    let sum = sum_dd(&squares).value();
    // ATen divides by max(0, n - correction): a positive sum over zero is +Inf, 0 / 0 is NaN.
    let variance = sum / n.saturating_sub(correction) as f64;
    let value = if take_sqrt { variance.sqrt() } else { variance };
    let abs = squares.iter().sum::<f64>().max(1.0);
    (value, abs, depth.max(1))
}

fn log_sum_exp(lane: &[f64]) -> f64 {
    if lane.is_empty() {
        return f64::NEG_INFINITY;
    }
    if lane.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    if lane.contains(&f64::INFINITY) {
        return f64::INFINITY;
    }
    if lane.iter().all(|value| *value == f64::NEG_INFINITY) {
        return f64::NEG_INFINITY;
    }

    let max = lane.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = lane.iter().map(|value| (value - max).exp()).sum();
    max + sum.ln()
}

fn scan_values(family: &str, values: &[f64], shape: &[usize], attributes: &[u8]) -> OracleValues {
    let axis = super::eval_act::softmax_dim(attributes, shape.len());
    let mut out = vec![0.0; values.len()];
    let mut abs_sums = vec![1.0; values.len()];
    let mut depths = vec![1u64; values.len()];

    if values.is_empty() {
        return packed(out, abs_sums, depths, "scan_row");
    }

    let extent = shape.get(axis).copied().unwrap_or(values.len().max(1));
    let rows = values.len() / extent.max(1);

    for row in 0..rows {
        let mut lane = Vec::with_capacity(extent);
        for index in 0..extent {
            lane.push(values[super::eval_act::softmax_index(shape, axis, row, index)]);
        }

        let result = if family == "log_softmax" {
            log_softmax_row(&lane)
        } else if family == "cumsum" {
            prefix_sum(&lane)
        } else {
            prefix_prod(&lane)
        };

        let mut prefix_abs_sum = 0.0;
        for (index, value) in result.into_iter().enumerate() {
            let flat = super::eval_act::softmax_index(shape, axis, row, index);
            if flat < out.len() {
                // F32 publication may overflow while the live F64 carry remains finite.
                // Preserve the carry above; classify only this published prefix.
                out[flat] = if family != "log_softmax" && (value as f32).is_infinite() {
                    f64::from(value as f32)
                } else {
                    value
                };
                abs_sums[flat] = if family == "log_softmax" {
                    value.abs().max(1.0)
                } else {
                    if lane[index].is_finite() {
                        prefix_abs_sum += lane[index].abs();
                    }
                    prefix_abs_sum.max(1.0)
                };
                depths[flat] = canonical_sum_depth(index + 1).max(1);
            }
        }
    }

    let mut oracle = packed(out, abs_sums, depths, "scan_row");
    if family != "log_softmax" {
        oracle.signed_zeros = SignedZeroRule::Exact;
    }

    oracle
}

fn log_softmax_row(lane: &[f64]) -> Vec<f64> {
    // A +Inf entry makes `x - max` NaN for itself and the normalizer NaN for every entry:
    // ATen computes `x - max - log(sum(exp(x - max)))`, so the whole row is NaN even where the
    // mathematical limit would be -Inf (`logsumexp` itself is +Inf there).
    if lane.contains(&f64::INFINITY) {
        return vec![f64::NAN; lane.len()];
    }

    let lse = log_sum_exp(lane);
    lane.iter().map(|value| value - lse).collect()
}

fn prefix_sum(lane: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    lane.iter()
        .map(|value| {
            acc += *value;
            acc
        })
        .collect()
}

fn prefix_prod(lane: &[f64]) -> Vec<f64> {
    let mut acc = 1.0;
    lane.iter()
        .map(|value| {
            acc *= *value;
            acc
        })
        .collect()
}

fn row_grad(
    family: &str,
    lane: &[f64],
    scale: f64,
    order: f64,
    (correction, whole_tensor): (usize, bool),
) -> Vec<f64> {
    if family == "var" {
        return variance_grad(lane, scale, (correction, whole_tensor));
    }
    if family == "std" {
        return std_grad(lane, scale, (correction, whole_tensor));
    }
    if family == "logsumexp" {
        // ATen's derivative subtracts the published F32 result (S17.00e).
        let lse = f64::from(log_sum_exp(lane) as f32);
        return lane
            .iter()
            .map(|value| {
                let delta = (*value as f32) - (lse as f32);
                f64::from((scale as f32) * delta.exp())
            })
            .collect();
    }
    norm_grad(lane, scale, order)
}

/// `var_backward`: `(2 / dof) * seed * (value - mean)` with `dof = n - correction`. The
/// whole-tensor form at `dof <= 0` is the seed times NaN where the value equals the mean and times
/// `+Inf` elsewhere; the axis form divides by the signed `dof`, so zero gives infinity and a
/// negative count a negative finite factor.
fn variance_grad(lane: &[f64], scale: f64, (correction, whole_tensor): (usize, bool)) -> Vec<f64> {
    let n = lane.len();
    let mean = sum_dd(lane).value() / n as f64;
    let degrees_of_freedom = n as f64 - correction as f64;
    lane.iter()
        .map(|value| {
            if whole_tensor && degrees_of_freedom <= 0.0 {
                return scale
                    * if *value == mean {
                        f64::NAN
                    } else {
                        f64::INFINITY
                    };
            }
            (2.0 / degrees_of_freedom) * scale * (value - mean)
        })
        .collect()
}

/// `std_backward`: the variance gradient of the cotangent `seed / (2 * std)`, zero where `std` is
/// 0. At `n <= correction` the divisor is zero, so `std` is `+Inf` for a spread lane (cotangent
/// 0, then infinity times 0 is NaN at dof 0 and a signed zero below) and NaN for a constant one.
fn std_grad(lane: &[f64], scale: f64, (correction, whole_tensor): (usize, bool)) -> Vec<f64> {
    let n = lane.len();
    let mean = sum_dd(lane).value() / n as f64;
    let squares: Vec<f64> = lane.iter().map(|value| (value - mean).powi(2)).collect();
    let variance = sum_dd(&squares).value() / n.saturating_sub(correction) as f64;
    let deviation = variance.sqrt();
    let cotangent = if deviation == 0.0 {
        0.0
    } else {
        scale / (deviation * 2.0)
    };

    variance_grad(lane, cotangent, (correction, whole_tensor))
}

fn scan_grad(
    family: &str,
    values: &[f64],
    shape: &[usize],
    seed: &[f64],
    attributes: &[u8],
) -> Vec<f64> {
    let axis = super::eval_act::softmax_dim(attributes, shape.len());
    let mut grad = vec![0.0; values.len()];

    if values.is_empty() {
        return grad;
    }

    let extent = shape.get(axis).copied().unwrap_or(values.len().max(1));
    let rows = values.len() / extent.max(1);

    for row in 0..rows {
        let mut lane = Vec::with_capacity(extent);
        let mut gy = Vec::with_capacity(extent);
        for index in 0..extent {
            let flat = super::eval_act::softmax_index(shape, axis, row, index);
            lane.push(values.get(flat).copied().unwrap_or(0.0));
            gy.push(seed.get(flat).copied().unwrap_or(0.0));
        }

        let local = if family == "cumsum" {
            reverse_sum(&gy)
        } else if family == "cumprod" {
            cumprod_grad(&lane, &gy)
        } else {
            log_softmax_grad(&lane, &gy)
        };

        for (index, value) in local.into_iter().enumerate() {
            let flat = super::eval_act::softmax_index(shape, axis, row, index);
            if flat < grad.len() {
                grad[flat] = value;
            }
        }
    }

    grad
}

fn reverse_sum(seed: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; seed.len()];
    let mut acc = 0.0;

    for index in (0..seed.len()).rev() {
        acc += seed[index];
        out[index] = acc;
    }

    out
}

fn log_softmax_grad(lane: &[f64], seed: &[f64]) -> Vec<f64> {
    let y = log_softmax_row(lane);
    let dot: f64 = seed.iter().sum();
    y.into_iter()
        .zip(seed)
        .map(|(value, gy)| gy - value.exp() * dot)
        .collect()
}

fn cumprod_grad(lane: &[f64], seed: &[f64]) -> Vec<f64> {
    let y = prefix_prod(lane);
    let mut first = lane.len();
    let mut second = lane.len();

    for (index, value) in lane.iter().enumerate() {
        if *value == 0.0 {
            if first == lane.len() {
                first = index;
            } else {
                second = index;
                break;
            }
        }
    }

    let mut grad = vec![0.0; lane.len()];
    if first == lane.len() {
        let mut acc = 0.0;
        for index in (0..lane.len()).rev() {
            acc += seed[index] * y[index];
            grad[index] = acc / lane[index];
        }
        return grad;
    }

    if first > 0 {
        let mut acc = 0.0;
        for index in (0..first).rev() {
            acc += seed[index] * y[index];
            grad[index] = acc / lane[index];
        }
    }

    let mut running = if first == 0 { 1.0 } else { y[first - 1] };
    let mut total = 0.0;

    for index in first..second {
        if index > first {
            running *= lane[index];
        }
        total += seed[index] * running;
    }

    grad[first] = total;
    grad
}

fn packed(
    values: Vec<f64>,
    abs_sums: Vec<f64>,
    depths: Vec<u64>,
    exactness: &'static str,
) -> OracleValues {
    let uncertainty = vec![0.0; values.len()];
    OracleValues {
        values,
        abs_sums,
        depths,
        uncertainty,
        exactness,
        signed_zeros: SignedZeroRule::Ignore,
        bool_bytes: None,
    }
}

#[cfg(test)]
mod tests;
