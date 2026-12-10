//! Loss values and gradients against independent f64 formulas written from the definitions.
mod support;

use train_station::Tensor;
use train_station_examples::losses::{
    absolute_error, bce_with_logits_loss, cross_entropy, huber_error, huber_loss, l1_loss,
    l1_penalty, l2_penalty, mse_loss, smooth_l1_error, smooth_l1_loss, squared_error,
};

use support::loss_inputs::{errors, leaf, mean_all, sigmoid, softplus, sum_all};
use support::{
    assert_close, assert_gradient, close, gradient_values, numeric_gradient, values, wide,
};

#[test]
fn mse_value_and_gradient_match_the_definition() {
    // Value mean(e^2); gradient d/dp = 2 e / n.
    let (prediction_values, target_values) = ([1.0f32, 2.0, 3.0, -1.5], [1.0f32, 1.0, 5.0, 0.25]);
    let prediction = leaf(&prediction_values);
    let loss = mse_loss(&prediction, &Tensor::from_slice(&target_values).unwrap()).unwrap();
    loss.backward().unwrap();

    let residuals = errors(&prediction_values, &target_values);
    assert_close(
        &values(&loss),
        &[residuals.iter().map(|error| error * error).sum::<f64>() / 4.0],
        "mse",
    );
    let expected: Vec<f64> = residuals.iter().map(|error| 2.0 * error / 4.0).collect();
    assert_close(
        &values(&prediction.grad().unwrap()),
        &expected,
        "mse gradient",
    );
}

#[test]
fn bce_with_logits_matches_softplus_identity_and_is_stable() {
    // softplus(x) - y x per element; gradient (sigmoid(x) - y) / n; includes x = 0.
    let (logit_values, label_values) = (
        [-30.0f32, -2.5, 0.0, 0.3, 7.0, 40.0],
        [0.0f32, 1.0, 1.0, 0.25, 0.0, 1.0],
    );

    let logits = leaf(&logit_values);
    let labels = Tensor::from_slice(&label_values).unwrap();
    let loss = bce_with_logits_loss(&logits, &labels).unwrap();
    loss.backward().unwrap();

    let pairs = logit_values.iter().zip(&label_values);
    let reference = pairs
        .clone()
        .map(|(logit, label)| softplus(f64::from(*logit)) - f64::from(*label) * f64::from(*logit))
        .sum::<f64>()
        / 6.0;
    assert_close(&values(&loss), &[reference], "bce");

    let expected: Vec<f64> = pairs
        .map(|(logit, label)| (sigmoid(f64::from(*logit)) - f64::from(*label)) / 6.0)
        .collect();

    let gradient = values(&logits.grad().unwrap());
    assert_close(&gradient, &expected, "bce gradient");
    assert!(
        (gradient[2] - (0.5 - 1.0) / 6.0).abs() < 1e-7,
        "zero-logit derivative is 0.5 - y"
    );

    let extreme = bce_with_logits_loss(
        &Tensor::from_slice(&[1000.0f32, -1000.0]).unwrap(),
        &Tensor::from_slice(&[0.0f32, 1.0]).unwrap(),
    )
    .unwrap();
    assert_eq!(values(&extreme), [1000.0]);
}

#[test]
fn cross_entropy_matches_log_sum_exp_and_the_core_operation() {
    let rows = [
        [2.0f32, 1.0, 0.0, -1.0],
        [0.5, 0.5, 0.5, 0.5],
        [-3.0, 4.0, 1.0, 0.0],
    ];
    let classes = [0i64, 3, 1];
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let logits = Tensor::from_slice(&flat)
        .unwrap()
        .reshape(&[3, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let labels = Tensor::from_slice(&classes).unwrap();

    let composed = cross_entropy(&logits, &labels).unwrap();
    let exponent_sum =
        |row: &[f32; 4]| -> f64 { row.iter().map(|value| f64::from(*value).exp()).sum() };

    let reference: f64 = rows
        .iter()
        .zip(classes)
        .map(|(row, class)| exponent_sum(row).ln() - f64::from(row[class as usize]))
        .sum::<f64>()
        / 3.0;

    assert_close(&values(&composed), &[reference], "cross entropy");
    assert_close(
        &values(&logits.cross_entropy(&labels).unwrap()),
        &[reference],
        "core cross entropy",
    );

    composed.backward().unwrap();
    let gradient = values(&logits.grad().unwrap());

    for (row_index, (row, class)) in rows.iter().zip(classes).enumerate() {
        let sum = exponent_sum(row);
        for (column, value) in row.iter().enumerate() {
            let hot = f64::from(u8::from(column == class as usize));
            let want = (f64::from(*value).exp() / sum - hot) / 3.0;
            assert!(
                close(gradient[row_index * 4 + column], want),
                "ce gradient [{row_index}][{column}]"
            );
        }
    }
}

#[test]
fn huber_matches_the_definition_inside_outside_and_at_the_threshold() {
    let (prediction_values, target_values, delta) = (
        [1.5f32, -0.5, 2.0, 0.0, 0.3],
        [1.0f32, 2.0, 1.0, 1.0, 0.3],
        1.0f32,
    );

    let prediction = leaf(&prediction_values);
    let loss = huber_loss(
        &prediction,
        &Tensor::from_slice(&target_values).unwrap(),
        delta,
    )
    .unwrap();
    loss.backward().unwrap();

    let residuals = errors(&prediction_values, &target_values);
    let delta = f64::from(delta);

    let value = residuals
        .iter()
        .map(|error| {
            if error.abs() <= delta {
                0.5 * error * error
            } else {
                delta * (error.abs() - 0.5 * delta)
            }
        })
        .sum::<f64>()
        / 5.0;

    assert_close(&values(&loss), &[value], "huber");

    let expected: Vec<f64> = residuals
        .iter()
        .map(|error| error.clamp(-delta, delta) / 5.0)
        .collect();
    assert_close(
        &values(&prediction.grad().unwrap()),
        &expected,
        "huber gradient",
    );
}

#[test]
fn mse_and_mae_reductions_are_caller_composition() {
    // none = per-element value, sum = sum(none), mean = mean(none); one pair of the inputs ties.
    let (prediction_values, target_values) =
        ([1.5f32, -0.5, 2.0, 0.0, 0.3], [1.0f32, 2.0, 1.0, 1.0, 0.3]);
    let residuals = errors(&prediction_values, &target_values);
    let prediction = leaf(&prediction_values);
    let target = Tensor::from_slice(&target_values).unwrap();

    let squared = squared_error(&prediction, &target).unwrap();
    let want: Vec<f64> = residuals.iter().map(|error| error * error).collect();
    assert_close(&values(&squared), &want, "squared error none");
    assert_close(
        &values(&sum_all(&squared)),
        &[want.iter().sum()],
        "squared sum",
    );
    assert_close(
        &values(&mean_all(&squared)),
        &[want.iter().sum::<f64>() / 5.0],
        "squared mean",
    );
    assert_eq!(
        values(&mean_all(&squared)),
        values(&mse_loss(&prediction, &target).unwrap())
    );

    let absolute = absolute_error(&prediction, &target).unwrap();
    let want: Vec<f64> = residuals.iter().map(|error| error.abs()).collect();
    assert_close(&values(&absolute), &want, "absolute error none");
    assert_close(
        &values(&sum_all(&absolute)),
        &[want.iter().sum()],
        "absolute sum",
    );

    let loss = l1_loss(&prediction, &target).unwrap();
    assert_close(&values(&loss), &[want.iter().sum::<f64>() / 5.0], "mae");
    loss.backward().unwrap();

    // d/dp |e| / n = sign(e) / n, and the declared subgradient at the tie e = 0 is 0.
    let expected: Vec<f64> = residuals
        .iter()
        .map(|error| if *error == 0.0 { 0.0 } else { error.signum() } / 5.0)
        .collect();
    assert_close(&gradient_values(&prediction), &expected, "mae gradient");
    assert_eq!(
        gradient_values(&prediction)[4],
        0.0,
        "tie subgradient is exactly 0"
    );

    // The sum reduction scales the gradient by n.
    let again = leaf(&prediction_values);
    sum_all(&absolute_error(&again, &target).unwrap())
        .backward()
        .unwrap();
    let expected: Vec<f64> = expected.iter().map(|value| value * 5.0).collect();
    assert_close(
        &gradient_values(&again),
        &expected,
        "sum-reduced mae gradient",
    );
}

#[test]
fn huber_error_none_ties_and_invalid_threshold() {
    // |e| = delta exactly (e = +-1): both branches agree, the derivative is +-delta.
    let (prediction_values, target_values) = ([2.0f32, -1.0, 0.0, 3.0], [1.0f32, 0.0, 0.0, 0.5]);
    let prediction = leaf(&prediction_values);
    let target = Tensor::from_slice(&target_values).unwrap();
    let each = huber_error(&prediction, &target, 1.0).unwrap();
    assert_close(
        &values(&each),
        &[0.5, 0.5, 0.0, 2.0],
        "huber none, ties included",
    );

    sum_all(&each).backward().unwrap();
    assert_close(
        &gradient_values(&prediction),
        &[1.0, -1.0, 0.0, 1.0],
        "huber tie slopes",
    );

    for bad in [0.0f32, -0.0, -1.0, f32::NAN, f32::NEG_INFINITY] {
        assert!(
            huber_error(&prediction, &target, bad).is_err(),
            "delta {bad}"
        );
        assert!(
            huber_loss(&prediction, &target, bad).is_err(),
            "delta {bad}"
        );
    }
}

#[test]
fn smooth_l1_matches_the_definition_and_reduces_to_l1_at_zero_beta() {
    // 0.5 e^2 / beta where |e| < beta, otherwise |e| - 0.5 beta; derivative clamp(e / beta, -1, 1).
    let (prediction_values, target_values) = (
        [0.3f32, -0.2, 0.5, 1.5, -2.0, 0.0],
        [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    let target = Tensor::from_slice(&target_values).unwrap();

    for beta in [0.5f32, 1.0, 2.0] {
        let prediction = leaf(&prediction_values);
        let each = smooth_l1_error(&prediction, &target, beta).unwrap();
        let beta = f64::from(beta);

        let function = |point: &[f64]| -> f64 {
            point
                .iter()
                .map(|error| {
                    if error.abs() < beta {
                        0.5 * error * error / beta
                    } else {
                        error.abs() - 0.5 * beta
                    }
                })
                .sum::<f64>()
                / 6.0
        };

        let point = wide(&prediction);
        let per_element: Vec<f64> = point
            .iter()
            .map(|error| function(&[*error]) * 6.0)
            .collect();

        assert_close(&values(&each), &per_element, "smooth-l1 none");
        let loss = smooth_l1_loss(&prediction, &target, beta as f32).unwrap();
        assert_close(&values(&loss), &[function(&point)], "smooth-l1 mean");
        loss.backward().unwrap();

        let expected: Vec<f64> = point
            .iter()
            .map(|error| (error / beta).clamp(-1.0, 1.0) / 6.0)
            .collect();

        assert_close(&gradient_values(&prediction), &expected, "smooth-l1 slope");

        if beta != 0.5 {
            // The threshold is a tie for beta = 0.5 (e = 0.5); elsewhere compare with central differences too.
            assert_gradient(
                &gradient_values(&prediction),
                &numeric_gradient(&function, &point),
                "smooth-l1 difference",
            );
        }
    }

    let prediction = leaf(&prediction_values);
    let l1 = smooth_l1_loss(&prediction, &target, 0.0).unwrap();
    assert_eq!(
        values(&l1),
        values(&l1_loss(&prediction, &target).unwrap()),
        "beta 0 is L1"
    );

    for bad in [-0.5f32, f32::NAN, f32::NEG_INFINITY] {
        assert!(
            smooth_l1_error(&prediction, &target, bad).is_err(),
            "beta {bad}"
        );
    }
}

#[test]
fn penalties_sum_over_the_chosen_parameter_set() {
    let first = leaf(&[1.5f32, 0.0, -2.0]);
    let second = Tensor::from_slice(&[0.5f32, -0.25, 0.0, 3.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let unused = leaf(&[9.0f32]);

    let set = [first.clone(), second.clone()];
    let l1 = l1_penalty(&set).unwrap();
    assert_close(&values(&l1), &[1.5 + 2.0 + 0.5 + 0.25 + 3.0], "l1 penalty");

    l1.backward().unwrap();
    // sign(w), with the declared subgradient 0 at exactly 0.
    assert_close(
        &gradient_values(&first),
        &[1.0, 0.0, -1.0],
        "l1 gradient first",
    );
    assert_close(
        &gradient_values(&second),
        &[1.0, -1.0, 0.0, 1.0],
        "l1 gradient second",
    );

    assert!(
        unused.grad().is_none(),
        "a tensor outside the set is untouched"
    );

    let first = leaf(&[1.5f32, 0.0, -2.0]);
    let l2 = l2_penalty([&first]).unwrap();
    assert_close(&values(&l2), &[2.25 + 4.0], "l2 penalty");

    // Coefficient composition: c * sum(w^2) has gradient 2 c w.
    let scaled = l2.mul(&Tensor::scalar(0.1f32).unwrap()).unwrap();
    scaled.backward().unwrap();
    assert_close(&gradient_values(&first), &[0.3, 0.0, -0.4], "l2 gradient");

    let empty = l2_penalty(&[] as &[Tensor]).unwrap();
    assert_eq!(values(&empty), [0.0]);
    assert!(empty.shape().is_empty());
}
