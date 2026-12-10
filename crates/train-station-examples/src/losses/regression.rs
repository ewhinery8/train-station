//! Error, penalty and cosine losses. Ties are documented where a derivative is not unique:
//! `|x|` at 0 takes the subgradient `sign(0) = 0`; the Huber and smooth-L1 branches meet with
//! equal value and slope at `|e| = delta`, so that point is differentiable and the quadratic
//! branch is used there.
use train_station::{ReduceOptions, Tensor, TensorError};

use super::invalid;

/// `(prediction - target)^2` per element (reduction `none`).
pub fn squared_error(prediction: &Tensor, target: &Tensor) -> Result<Tensor, TensorError> {
    prediction.sub(target)?.square()
}

/// Mean squared error, PyTorch `mse_loss`: `mean((prediction - target)^2)` over every element.
pub fn mse_loss(prediction: &Tensor, target: &Tensor) -> Result<Tensor, TensorError> {
    squared_error(prediction, target)?.mean()
}

/// `|prediction - target|` per element (reduction `none`, the L1 error).
///
/// The derivative with respect to the prediction is `sign(e)`, and at the tie `e = 0` the
/// declared subgradient is `0`.
pub fn absolute_error(prediction: &Tensor, target: &Tensor) -> Result<Tensor, TensorError> {
    prediction.sub(target)?.abs()
}

/// Mean absolute error, PyTorch `l1_loss`: `mean(|prediction - target|)`; the derivative is
/// `sign(e) / n`.
pub fn l1_loss(prediction: &Tensor, target: &Tensor) -> Result<Tensor, TensorError> {
    absolute_error(prediction, target)?.mean()
}

/// Huber error per element with threshold `delta > 0` and `e = prediction - target`:
/// `0.5 * e^2` where `|e| <= delta`, otherwise `delta * (|e| - 0.5 * delta)`.
///
/// The derivative with respect to the prediction is `clamp(e, -delta, delta)`.
///
/// `delta` follows PyTorch `huber_loss` (`delta > 0`): `+inf` is accepted and every finite
/// residual takes the quadratic branch, so the error is `0.5 * e^2` with derivative `e`. A
/// residual of `+-inf` is `NaN` in the value (PyTorch's `inf * (inf - inf)`) with the derivative
/// `+-inf`; no `inf * 0` is formed on the unselected branch, so the gradient of every finite
/// residual stays finite.
///
/// # Errors
/// `delta` is not positive (zero, negative or `NaN`), or a Tensor operation fails.
pub fn huber_error(
    prediction: &Tensor,
    target: &Tensor,
    delta: f32,
) -> Result<Tensor, TensorError> {
    if delta.is_nan() || delta <= 0.0 {
        return Err(invalid("huber delta must be positive"));
    }

    let error = prediction.sub(target)?;
    let magnitude = error.abs()?;
    let quadratic = error.square()?.mul(&Tensor::scalar(0.5f32)?)?;

    if delta.is_infinite() {
        // The linear branch would put `0 * inf` into the backward pass. `|e| - |e|` is 0 for a
        // finite residual and NaN for an infinite one, with a zero derivative.
        return quadratic.add(&magnitude.sub(&magnitude)?);
    }

    let linear = magnitude
        .sub(&Tensor::scalar(0.5 * delta)?)?
        .mul(&Tensor::scalar(delta)?)?;
    let inside = magnitude.le(&Tensor::scalar(delta)?)?;

    quadratic.where_cond(&inside, &linear)
}

/// Huber loss with threshold `delta`, mean over all elements; the derivative with respect to
/// the prediction is `clamp(e, -delta, delta) / n`.
pub fn huber_loss(prediction: &Tensor, target: &Tensor, delta: f32) -> Result<Tensor, TensorError> {
    huber_error(prediction, target, delta)?.mean()
}

/// Smooth-L1 error per element with `beta >= 0` (PyTorch `smooth_l1_loss`):
/// `0.5 * e^2 / beta` where `|e| < beta`, otherwise `|e| - 0.5 * beta`. It is the Huber error
/// with `delta = beta` divided by `beta`, so its derivative is `clamp(e / beta, -1, 1)`.
/// `beta = 0` is the L1 error.
///
/// `beta` follows PyTorch (`beta >= 0`): `+inf` is accepted. Every finite residual then has value
/// `0` and derivative `0` (`0.5 * e^2 / inf`, `e / inf`), and a residual of `+-inf` is `NaN` in
/// the value (`inf - 0.5 * inf`) with the derivative `+-1` (PyTorch's `x >= beta` branch), so no
/// `inf * 0` or `inf / inf` is formed in the backward pass.
///
/// # Errors
/// `beta` is negative or `NaN`, or a Tensor operation fails.
pub fn smooth_l1_error(
    prediction: &Tensor,
    target: &Tensor,
    beta: f32,
) -> Result<Tensor, TensorError> {
    if beta.is_nan() || beta < 0.0 {
        return Err(invalid("smooth-L1 beta must be non-negative"));
    }

    if beta == 0.0 {
        return absolute_error(prediction, target);
    }

    if beta.is_infinite() {
        // Quadratic branch below the (infinite) threshold: value and slope are exactly 0. The
        // linear branch `|e| - inf` is selected only by an infinite or NaN residual.
        let error = prediction.sub(target)?;
        let magnitude = error.abs()?;
        let inside = magnitude.lt(&Tensor::scalar(beta)?)?;
        let flat = error.mul(&Tensor::scalar(0.0f32)?)?;
        let linear = magnitude.sub(&Tensor::scalar(beta)?)?;
        return flat.where_cond(&inside, &linear);
    }

    huber_error(prediction, target, beta)?.div(&Tensor::scalar(beta)?)
}

/// Smooth-L1 loss, mean over all elements.
pub fn smooth_l1_loss(
    prediction: &Tensor,
    target: &Tensor,
    beta: f32,
) -> Result<Tensor, TensorError> {
    smooth_l1_error(prediction, target, beta)?.mean()
}

/// Sum of `|w|` over every element of every Tensor of the set; the caller chooses the set (for
/// example weights without biases) and multiplies by its coefficient. The derivative is
/// `sign(w)`, and an element at exactly 0 has the declared subgradient `0`. An empty set is the
/// untracked scalar `0`.
pub fn l1_penalty<'a>(
    parameters: impl IntoIterator<Item = &'a Tensor>,
) -> Result<Tensor, TensorError> {
    penalty(parameters, |parameter| parameter.abs())
}

/// Sum of `w^2` over every element of every Tensor of the set (not halved, so the derivative is
/// `2 w`); the caller multiplies by its coefficient. An empty set is the untracked scalar `0`.
pub fn l2_penalty<'a>(
    parameters: impl IntoIterator<Item = &'a Tensor>,
) -> Result<Tensor, TensorError> {
    penalty(parameters, |parameter| parameter.square())
}

fn penalty<'a>(
    parameters: impl IntoIterator<Item = &'a Tensor>,
    each: impl Fn(&Tensor) -> Result<Tensor, TensorError>,
) -> Result<Tensor, TensorError> {
    let mut total: Option<Tensor> = None;
    for parameter in parameters {
        let part = each(parameter)?.sum()?;
        total = Some(match total {
            Some(sum) => sum.add(&part)?,
            None => part,
        });
    }

    total.map_or_else(|| Tensor::scalar(0.0f32), Ok)
}

/// Cosine similarity over the last axis, `<x, y> / (max(|x|, eps) * max(|y|, eps))`, one value
/// per row (the last axis is reduced, leading axes broadcast).
///
/// Each vector is divided by its own norm clamped below at `epsilon`, and the clamp follows
/// PyTorch `cosine_similarity`: the clamped value is the divisor, but the derivative of that
/// divisor is the derivative of the unclamped norm, `x / |x|` (`0` at the zero vector). So a zero
/// vector has similarity exactly `0` and the finite derivative `y / (max(|y|, eps) * eps)`, and a
/// nonzero vector below `eps` is divided by the constant `eps` yet still differentiates its own
/// norm: `d(x / eps) = I / eps - x x^T / (|x| eps^2)`, which is not the derivative of the
/// function's constant branch. Above `eps` the derivative is the ordinary smooth one. The norm
/// is compared with `eps` directly (not squared), a tie takes `eps`, and a `NaN` norm stays `NaN`.
/// Squared norms must not overflow `f32` (elements below about `1e19`).
///
/// `epsilon` is `>= 0` as in PyTorch. `epsilon = +inf` divides every finite vector by infinity
/// (similarity `0`, derivative `0`). `epsilon = 0` floors nothing, so a zero vector is `0 / 0 =
/// NaN` as in PyTorch.
///
/// # Errors
/// `epsilon` is negative or `NaN`, the Tensors are rank 0, their last axes differ, or a Tensor
/// operation fails. An empty last axis is accepted: its similarity is `0`, as in PyTorch.
pub fn cosine_similarity(
    left: &Tensor,
    right: &Tensor,
    epsilon: f32,
) -> Result<Tensor, TensorError> {
    if epsilon.is_nan() || epsilon < 0.0 {
        return Err(invalid("cosine epsilon must be non-negative"));
    }

    if left.shape().last().is_none() || left.shape().last() != right.shape().last() {
        return Err(invalid(
            "cosine similarity needs rank 1 or more and equal last axes",
        ));
    }

    let last = ReduceOptions::new([-1isize], true);
    let zero = Tensor::scalar(0.0f32)?;
    let one = Tensor::scalar(1.0f32)?;
    let floor = Tensor::scalar(epsilon)?;

    let unit = |vector: &Tensor| -> Result<Tensor, TensorError> {
        let squared = vector.square()?.sum_dims(&last)?;

        // The slope carrier is `sqrt` of a valid operand, so the zero vector has slope 0, not NaN.
        let slope_norm = squared.where_cond(&squared.gt(&zero)?, &one)?.sqrt()?;

        // The divisor's value is `max(|x|, eps)` computed outside the graph. Adding it to
        // `slope_norm - slope_norm.detach()` (exactly 0) keeps that value and the norm's slope.
        let clamped_norm = squared.detach().sqrt()?.maximum(&floor)?;
        let divisor = slope_norm.sub(&slope_norm.detach())?.add(&clamped_norm)?;
        vector.div(&divisor)
    };

    unit(left)?
        .mul(&unit(right)?)?
        .sum_dims(&ReduceOptions::new([-1isize], false))
}

/// `1 - cosine_similarity` per row (reduction `none`).
pub fn cosine_distance(left: &Tensor, right: &Tensor, epsilon: f32) -> Result<Tensor, TensorError> {
    Tensor::scalar(1.0f32)?.sub(&cosine_similarity(left, right, epsilon)?)
}

/// Mean over rows of `1 - cosine_similarity`.
pub fn cosine_loss(left: &Tensor, right: &Tensor, epsilon: f32) -> Result<Tensor, TensorError> {
    cosine_distance(left, right, epsilon)?.mean()
}
