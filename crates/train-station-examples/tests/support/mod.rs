//! Shared helpers of the integration tests: exact bit comparison, scratch directories and the
//! f64 reference formulas the F32 Tensor results are checked against.
#![allow(dead_code)]
pub mod checkpoint_edits;
pub mod class_loss_reference;
pub mod convolution_reference;
pub mod cosine_reference;
pub mod loss_inputs;
pub mod references;

use std::fs;
use std::path::PathBuf;

use train_station::{ErrorKind, Tensor, TensorError};
use train_station_examples::data;
use train_station_examples::store::Parameters;

pub fn bits(tensor: &Tensor) -> Vec<u32> {
    data::bits(tensor).unwrap()
}

pub fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

pub fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "train-station-examples-{name}-{}",
        std::process::id()
    ));

    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();

    directory
}

/// Reference tolerance: 4e-6 relative to `1 + |reference|`, about 64 F32 ulps, which covers
/// the rounding of a handful of F32 operations per update through four updates.
pub const TOLERANCE: f64 = 4e-6;

pub fn close(actual: f32, reference: f64) -> bool {
    (f64::from(actual) - reference).abs() <= TOLERANCE * (1.0 + reference.abs())
}

pub fn assert_close(actual: &[f32], reference: &[f64], context: &str) {
    assert_eq!(actual.len(), reference.len(), "{context}: length");
    for (index, (&got, &want)) in actual.iter().zip(reference).enumerate() {
        assert!(
            close(got, want),
            "{context}[{index}]: got {got}, reference {want}"
        );
    }
}

/// The objective `sum((weight - target)^2)` minimized from `start` for `updates` updates.
pub struct SquaredDistance<'a> {
    pub start: &'a [f64],
    pub target: &'a [f64],
    pub updates: usize,
}

/// Gradient of `sum((weight - target)^2)`.
pub fn squared_distance_gradient(weights: &[f64], target: &[f64]) -> Vec<f64> {
    weights
        .iter()
        .zip(target)
        .map(|(weight, goal)| 2.0 * (weight - goal))
        .collect()
}

/// Independent f64 optimizer references on the objective; each returns the weights after every
/// update. Equations are written from the definitions, not from the example code.
pub fn sgd_reference(
    objective: &SquaredDistance<'_>,
    (learning_rate, momentum, nesterov): (f64, f64, bool),
) -> Vec<Vec<f64>> {
    let (target, updates) = (objective.target, objective.updates);
    let mut weights = objective.start.to_vec();
    let mut velocity = vec![0.0; weights.len()];
    let mut history = Vec::new();

    for _ in 0..updates {
        let gradient = squared_distance_gradient(&weights, target);

        for index in 0..weights.len() {
            velocity[index] = momentum * velocity[index] + gradient[index];
            let direction = if nesterov {
                gradient[index] + momentum * velocity[index]
            } else {
                velocity[index]
            };
            weights[index] -= learning_rate * direction;
        }

        history.push(weights.clone());
    }

    history
}

pub struct AdamReference {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    pub amsgrad: bool,
}

pub fn adamw_reference(objective: &SquaredDistance<'_>, settings: &AdamReference) -> Vec<Vec<f64>> {
    let (target, updates) = (objective.target, objective.updates);
    let mut weights = objective.start.to_vec();
    let (mut first, mut second, mut maximum) = (
        vec![0.0; weights.len()],
        vec![0.0; weights.len()],
        vec![0.0; weights.len()],
    );
    let mut history = Vec::new();

    for step in 1..=updates {
        let gradient = squared_distance_gradient(&weights, target);
        let step = i32::try_from(step).unwrap();
        let (correction1, correction2) = (
            1.0 - settings.beta1.powi(step),
            1.0 - settings.beta2.powi(step),
        );

        for index in 0..weights.len() {
            weights[index] *= 1.0 - settings.learning_rate * settings.weight_decay;
            first[index] = settings.beta1 * first[index] + (1.0 - settings.beta1) * gradient[index];
            second[index] =
                settings.beta2 * second[index] + (1.0 - settings.beta2) * gradient[index].powi(2);
            maximum[index] = f64::max(maximum[index], second[index]);
            let used = if settings.amsgrad {
                maximum[index]
            } else {
                second[index]
            };
            let denominator = (used / correction2).sqrt() + settings.epsilon;
            weights[index] -= settings.learning_rate / correction1 * first[index] / denominator;
        }

        history.push(weights.clone());
    }

    history
}

pub fn rmsprop_reference(
    objective: &SquaredDistance<'_>,
    (learning_rate, alpha, epsilon): (f64, f64, f64),
) -> Vec<Vec<f64>> {
    let (target, updates) = (objective.target, objective.updates);
    let mut weights = objective.start.to_vec();
    let mut average = vec![0.0; weights.len()];
    let mut history = Vec::new();

    for _ in 0..updates {
        let gradient = squared_distance_gradient(&weights, target);
        for index in 0..weights.len() {
            average[index] = alpha * average[index] + (1.0 - alpha) * gradient[index].powi(2);
            weights[index] -= learning_rate * gradient[index] / (average[index].sqrt() + epsilon);
        }

        history.push(weights.clone());
    }

    history
}

pub fn adagrad_reference(
    objective: &SquaredDistance<'_>,
    (learning_rate, epsilon): (f64, f64),
) -> Vec<Vec<f64>> {
    let (target, updates) = (objective.target, objective.updates);
    let mut weights = objective.start.to_vec();
    let mut accumulated = vec![0.0; weights.len()];
    let mut history = Vec::new();

    for _ in 0..updates {
        let gradient = squared_distance_gradient(&weights, target);
        for index in 0..weights.len() {
            accumulated[index] += gradient[index].powi(2);
            weights[index] -=
                learning_rate * gradient[index] / (accumulated[index].sqrt() + epsilon);
        }

        history.push(weights.clone());
    }

    history
}

/// F32 Tensor values widened to f64.
pub fn wide(tensor: &Tensor) -> Vec<f64> {
    values(tensor)
        .iter()
        .map(|&value| f64::from(value))
        .collect()
}

/// Central-difference gradient of `function` at `point` (step 1e-5 in f64, truncation error
/// about 1e-10 for the smooth functions used here).
pub fn numeric_gradient(function: &dyn Fn(&[f64]) -> f64, point: &[f64]) -> Vec<f64> {
    let step = 1e-5;
    (0..point.len())
        .map(|index| {
            let mut up = point.to_vec();
            let mut down = point.to_vec();
            up[index] += step;
            down[index] -= step;
            (function(&up) - function(&down)) / (2.0 * step)
        })
        .collect()
}

/// Gradient tolerance: the analytic F32 gradient against an f64 central difference, relative to
/// `1 + |reference|` (F32 rounding through a few dozen operations is below 1e-4).
pub const GRADIENT_TOLERANCE: f64 = 2e-4;

pub fn assert_gradient(actual: &[f32], reference: &[f64], context: &str) {
    assert_eq!(actual.len(), reference.len(), "{context}: length");
    for (index, (&got, &want)) in actual.iter().zip(reference).enumerate() {
        assert!(
            (f64::from(got) - want).abs() <= GRADIENT_TOLERANCE * (1.0 + want.abs()),
            "{context}[{index}]: got {got}, reference {want}"
        );
    }
}

/// Deterministic pseudo-random values in `[-1, 1)` for building f64 test inputs (a fixed
/// linear congruential recurrence, independent of the Tensor library under test).
pub fn pseudo(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);

    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}

/// `[rows, cols] x [cols, inner]` in f64, row-major.
pub fn matmul(left: &[f64], right: &[f64], (rows, cols, inner): (usize, usize, usize)) -> Vec<f64> {
    let mut output = vec![0.0; rows * inner];

    for row in 0..rows {
        for column in 0..inner {
            output[row * inner + column] = (0..cols)
                .map(|k| left[row * cols + k] * right[k * inner + column])
                .sum();
        }
    }

    output
}

/// `[rows, cols]` transposed.
pub fn transpose(matrix: &[f64], (rows, cols): (usize, usize)) -> Vec<f64> {
    let mut output = vec![0.0; rows * cols];

    for row in 0..rows {
        for column in 0..cols {
            output[column * rows + row] = matrix[row * cols + column];
        }
    }

    output
}

/// A Tensor of `shape` filled with the deterministic [`pseudo`] values of `seed`.
pub fn tensor(shape: &[usize], seed: u64) -> Tensor {
    Tensor::from_slice(&pseudo(seed, shape.iter().product()))
        .unwrap()
        .reshape(shape)
        .unwrap()
}

/// The same values as a fresh trainable leaf.
pub fn leaf(shape: &[usize], seed: u64) -> Tensor {
    tensor(shape, seed).detach().requires_grad(true).unwrap()
}

/// Gradient values of a leaf; panics when none was published.
pub fn gradient_values(tensor: &Tensor) -> Vec<f32> {
    values(&tensor.grad().expect("a gradient was published"))
}

/// Replaces every parameter of `store` with deterministic values (state tensors are not
/// touched; use for stores without state).
pub fn filled(store: &mut Parameters, seed: u64) {
    let tensors = store
        .parameters()
        .iter()
        .enumerate()
        .map(|(index, parameter)| tensor(parameter.shape(), seed + index as u64))
        .collect();
    store.assign(tensors).unwrap();
}

/// A planted fault is detected when the correct implementation passes an independent check and
/// the faulty one fails it.
pub fn assert_detected(fault: &str, (correct, faulty): (bool, bool)) {
    assert!(
        correct,
        "{fault}: the correct implementation passes its check"
    );
    assert!(
        !faulty,
        "{fault}: the planted fault must fail the same check"
    );
}

pub fn close_to(actual: &[f32], reference: &[f64]) -> bool {
    actual.len() == reference.len()
        && actual
            .iter()
            .zip(reference)
            .all(|(&actual_value, &reference_value)| {
                (f64::from(actual_value) - reference_value).abs()
                    <= 4e-5 * (1.0 + reference_value.abs())
            })
}

/// The kind of the error a call raises at record time or at its first evaluation.
#[track_caller]
pub fn error_kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result
        .and_then(|output| output.eval().map(|_| ()))
        .expect_err("the call must fail")
        .kind()
}
