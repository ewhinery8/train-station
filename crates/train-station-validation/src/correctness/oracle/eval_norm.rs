//! Independent F64 vector norm and its input gradient (LibTorch `linalg.vector_norm`).

use crate::correctness::oracle::ddouble::sum_dd;

fn vector_norm(lane: &[f64], order: f64) -> f64 {
    if lane.is_empty() {
        return if order < 0.0 || order == f64::INFINITY {
            f64::NAN
        } else {
            0.0
        };
    }
    if order == 0.0 {
        return lane.iter().filter(|value| **value != 0.0).count() as f64;
    }
    if lane.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    if order == f64::INFINITY {
        return lane.iter().map(|value| value.abs()).fold(0.0, f64::max);
    }
    if order == f64::NEG_INFINITY {
        return lane
            .iter()
            .map(|value| value.abs())
            .fold(f64::INFINITY, f64::min);
    }
    if order.to_bits() == 2.0f64.to_bits() {
        let squares: Vec<f64> = lane.iter().map(|value| value * value).collect();
        return nonnegative_sum(&squares).sqrt();
    }
    // `|0|^p` is +Inf for finite p<0, and Inf^(1/p) is 0. A double-double sum of
    // that infinity is not a stand-in for the root.
    if order < 0.0 && lane.contains(&0.0) {
        return 0.0;
    }

    let powers: Vec<f64> = lane
        .iter()
        .map(|value| {
            if value.is_nan() {
                f64::NAN
            } else {
                value.abs().powf(order)
            }
        })
        .collect();
    nonnegative_sum(&powers).powf(1.0 / order)
}

/// Double-double sum of nonnegative terms. An infinite term makes the sum
/// `+Inf`; the error-free transformation would turn `Inf - Inf` into NaN.
fn nonnegative_sum(terms: &[f64]) -> f64 {
    if terms.contains(&f64::INFINITY) {
        return f64::INFINITY;
    }
    sum_dd(terms).value()
}

/// Input gradient of the vector norm under LibTorch's `norm_backward` (v2.14.0
/// `FunctionsManual.cpp`), evaluated in IEEE f64 at the norm the f32 op publishes.
///
/// Each order class is its own expression with no nonfinite shortcut: an
/// infinite or NaN norm, seed or lane reaches the result through IEEE
/// arithmetic, as in LibTorch (`[1, Inf]` at `p = 2` is `[0, NaN]`). `p = 0`
/// has no derivative; LibTorch returns no gradient, which accumulates as zero.
pub(super) fn norm_grad(lane: &[f64], seed: f64, order: f64) -> Vec<f64> {
    let norm = published_norm(lane, order);

    let sign = |value: f64| -> f64 {
        if value > 0.0 {
            1.0
        } else if value < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let masked_zero = |value: f64, replacement: f64| if norm == 0.0 { replacement } else { value };

    if order == 0.0 {
        return vec![0.0; lane.len()];
    }
    if order == 1.0 {
        return lane.iter().map(|x| sign(*x) * seed).collect();
    }
    if order == 2.0 {
        return lane
            .iter()
            .map(|x| seed * masked_zero(x / norm, 0.0))
            .collect();
    }
    if order.is_infinite() {
        let argmax = |x: f64| x.abs() == norm || x.is_nan();
        let count = lane.iter().filter(|x| argmax(**x)).count() as f64;
        return lane
            .iter()
            .map(|x| sign(*x) * ((seed / count) * if argmax(*x) { 1.0 } else { 0.0 }))
            .collect();
    }
    if order < 1.0 {
        return lane
            .iter()
            .map(|x| {
                let magnitude = if *x == 0.0 {
                    0.0
                } else {
                    x.abs().powf(order - 1.0)
                };
                sign(*x) * magnitude * seed * norm.powf(1.0 - order)
            })
            .collect();
    }

    let scale = masked_zero(seed / norm.powf(order - 1.0), 0.0);
    lane.iter()
        .map(|x| {
            if order < 2.0 {
                sign(*x) * x.abs().powf(order - 1.0) * scale
            } else {
                x * x.abs().powf(order - 2.0) * scale
            }
        })
        .collect()
}

/// The norm as the f32 op publishes it. A power sum past `f32::MAX` is `+Inf`
/// in f32 (`[1e30, 1e30]` at `p = 2` has norm `Inf`, in LibTorch too), so the
/// root of it is `Inf` for `p > 0` and 0 for `p < 0`.
pub(super) fn published_norm(lane: &[f64], order: f64) -> f64 {
    let exact = vector_norm(lane, order);

    if order == 0.0 || order.is_infinite() || !exact.is_finite() {
        return exact;
    }
    if exact.powf(order) > f64::from(f32::MAX) {
        return if order > 0.0 { f64::INFINITY } else { 0.0 };
    }

    exact
}
