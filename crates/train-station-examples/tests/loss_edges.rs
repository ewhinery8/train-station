//! Edge and failure audit of composition rows 9-11 (regression, BCE and class losses): operand
//! shape and dtype failures, broadcast values and gradients, empty inputs, NaN, targets outside
//! `[0, 1]`, empty class batches, weight gradients and strided labels, against f64 references.
mod support;

use train_station::{ErrorKind, F64_DTYPE, ReduceOptions, Tensor};
use train_station_examples::losses::{
    ClassLossOptions, absolute_error, bce_with_logits_elements, bce_with_logits_loss, cosine_loss,
    cosine_similarity, cross_entropy_terms, cross_entropy_with, cross_entropy_with_safe_mean,
    huber_error, huber_loss, kl_div_elements, kl_div_loss, l1_loss, mse_loss, nll_loss_with,
    smooth_l1_error, smooth_l1_loss, squared_error,
};

use support::{
    assert_close, assert_gradient, error_kind, gradient_values, numeric_gradient, values, wide,
};

fn vector(data: &[f32]) -> Tensor {
    Tensor::from_slice(data).unwrap()
}

fn matrix(data: &[f32], shape: &[usize]) -> Tensor {
    vector(data).reshape(shape).unwrap()
}

fn leaf(data: &[f32], shape: &[usize]) -> Tensor {
    matrix(data, shape).requires_grad(true).unwrap()
}

fn labels(data: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_slice(data).unwrap().reshape(shape).unwrap()
}

fn softplus(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

#[test]
fn regression_losses_preserve_f64_and_refuse_invalid_shapes_and_thresholds() {
    let three = vector(&[1.0, 2.0, 3.0]);
    let two = vector(&[1.0, 2.0]);
    let wide_three = three.cast(&F64_DTYPE).unwrap();

    // Shape failures come from the first subtraction, before any value is computed.
    assert_eq!(error_kind(squared_error(&three, &two)), ErrorKind::Shape);
    assert_eq!(error_kind(mse_loss(&two, &three)), ErrorKind::Shape);
    assert_eq!(error_kind(absolute_error(&three, &two)), ErrorKind::Shape);
    assert_eq!(error_kind(l1_loss(&three, &two)), ErrorKind::Shape);
    assert_eq!(error_kind(huber_loss(&three, &two, 1.0)), ErrorKind::Shape);
    assert_eq!(
        error_kind(smooth_l1_loss(&three, &two, 1.0)),
        ErrorKind::Shape
    );
    assert_eq!(
        error_kind(bce_with_logits_loss(&three, &two)),
        ErrorKind::Shape
    );
    assert_eq!(error_kind(kl_div_loss(&three, &two)), ErrorKind::Shape);

    assert_eq!(
        mse_loss(&wide_three, &wide_three)
            .unwrap()
            .item::<f64>()
            .unwrap(),
        0.0
    );

    for loss in [
        mse_loss(&wide_three, &three).unwrap(),
        huber_loss(&wide_three, &three, 1.0).unwrap(),
        smooth_l1_loss(&three, &wide_three, 1.0).unwrap(),
    ] {
        assert_eq!(loss.item::<f64>().unwrap(), 0.0);
    }

    let bce = bce_with_logits_loss(&wide_three, &wide_three).unwrap();
    let expected_bce = [1.0f64, 2.0, 3.0]
        .map(|value| softplus(value) - value * value)
        .iter()
        .sum::<f64>()
        / 3.0;
    assert!((bce.item::<f64>().unwrap() - expected_bce).abs() < 1e-14);

    let cosine = cosine_loss(&wide_three, &wide_three, 1e-8).unwrap();
    assert!(cosine.item::<f64>().unwrap().abs() < 1e-14);

    let kl = kl_div_loss(&wide_three, &wide_three).unwrap();
    let expected_kl = [1.0f64, 2.0, 3.0]
        .map(|value| value * (value.ln() - value))
        .iter()
        .sum::<f64>()
        / 3.0;
    assert!((kl.item::<f64>().unwrap() - expected_kl).abs() < 1e-14);

    // Thresholds that PyTorch refuses are refused before a Tensor is built.
    for delta in [0.0f32, -1.0, f32::NAN] {
        assert!(huber_error(&three, &three, delta).is_err(), "delta {delta}");
    }

    for beta in [-1.0f32, f32::NAN] {
        assert!(
            smooth_l1_error(&three, &three, beta).is_err(),
            "beta {beta}"
        );
    }
}

#[test]
fn regression_losses_broadcast_with_a_summed_gradient_and_stay_empty_or_nan() {
    // [2, 1] against [3] broadcasts to [2, 3]; the prediction gradient sums over the broadcast
    // axis and the target (a vector of three) sums over the broadcast rows.
    let prediction_data = [0.5f32, -1.5];
    let target_data = [1.0f32, -0.25, 2.0];
    let prediction = leaf(&prediction_data, &[2, 1]);
    let target = leaf(&target_data, &[3]);
    let elements = squared_error(&prediction, &target).unwrap();
    assert_eq!(elements.shape(), [2, 3]);

    let loss = mse_loss(&prediction, &target).unwrap();
    let mut reference = 0.0f64;
    let mut prediction_slope = [0.0f64; 2];
    let mut target_slope = [0.0f64; 3];
    for (row, prediction_value) in prediction_data.iter().enumerate() {
        for (column, target_value) in target_data.iter().enumerate() {
            let error = f64::from(*prediction_value) - f64::from(*target_value);
            reference += error * error / 6.0;
            prediction_slope[row] += error / 3.0;
            target_slope[column] -= error / 3.0;
        }
    }

    assert_close(&values(&loss), &[reference], "broadcast mse");

    loss.backward().unwrap();
    assert_eq!(prediction.grad().unwrap().shape(), [2, 1]);
    assert_eq!(target.grad().unwrap().shape(), [3]);
    assert_close(
        &gradient_values(&prediction),
        &prediction_slope,
        "prediction slope",
    );
    assert_close(&gradient_values(&target), &target_slope, "target slope");

    // A NaN element poisons only its own error and the reductions; its neighbors stay finite.
    let with_nan = vector(&[1.0, f32::NAN, 3.0]);
    let zeros = vector(&[0.0; 3]);

    let errors = values(&squared_error(&with_nan, &zeros).unwrap());
    assert_eq!((errors[0], errors[2]), (1.0, 9.0));
    assert!(errors[1].is_nan());
    assert!(values(&mse_loss(&with_nan, &zeros).unwrap())[0].is_nan());
    assert!(values(&l1_loss(&with_nan, &zeros).unwrap())[0].is_nan());

    // An empty input keeps its shape per element, sums to zero and has a NaN mean (0 / 0), the
    // PyTorch `mean` of nothing; the reduction is the caller's composition.
    let empty = matrix(&[], &[0, 3]);
    assert_eq!(squared_error(&empty, &empty).unwrap().shape(), [0, 3]);

    let sum = absolute_error(&empty, &empty)
        .unwrap()
        .sum_dims(&ReduceOptions::all())
        .unwrap();
    assert_eq!(values(&sum), [0.0]);

    for (name, loss) in [
        ("mse", mse_loss(&empty, &empty).unwrap()),
        ("mae", l1_loss(&empty, &empty).unwrap()),
        ("huber", huber_loss(&empty, &empty, 1.0).unwrap()),
        ("smooth_l1", smooth_l1_loss(&empty, &empty, 1.0).unwrap()),
        ("bce", bce_with_logits_loss(&empty, &empty).unwrap()),
    ] {
        assert!(values(&loss)[0].is_nan(), "{name} of nothing");
    }
}

#[test]
fn cosine_failures_and_the_empty_last_axis() {
    let rank_zero = Tensor::scalar(1.0f32).unwrap();
    assert!(cosine_similarity(&rank_zero, &rank_zero, 1e-8).is_err());

    let left = matrix(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let right = matrix(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert!(cosine_similarity(&left, &right, 1e-8).is_err());
    assert!(cosine_similarity(&left, &left, -1e-8).is_err());
    assert!(cosine_similarity(&left, &left, f32::NAN).is_err());

    // An empty last axis is the empty dot product over `max(0, eps)^2`: similarity 0 per row, as
    // PyTorch returns, with distance 1 and an empty-but-valid gradient.
    let hollow = leaf(&[], &[2, 0]);
    let similarity = cosine_similarity(&hollow, &hollow, 1e-8).unwrap();
    assert_eq!(similarity.shape(), [2]);
    assert_eq!(values(&similarity), [0.0, 0.0]);

    let loss = cosine_loss(&hollow, &hollow, 1e-8).unwrap();
    assert_eq!(values(&loss), [1.0]);
    loss.backward().unwrap();
    assert_eq!(hollow.grad().unwrap().shape(), [2, 0]);
}

#[test]
fn bce_targets_outside_the_unit_range_follow_the_pytorch_formula() {
    // Targets are unchecked, as in PyTorch: the loss is `(1 - y) x + softplus(-x)` for any `y`,
    // so soft labels beyond [0, 1] keep a finite value and the slope `sigmoid(x) - y`.
    let logits_data = [-3.0f32, -0.5, 0.0, 0.75, 4.0];
    let targets_data = [-1.5f32, 2.0, 3.0, -0.25, 1.5];
    let logits = leaf(&logits_data, &[5]);
    let targets = leaf(&targets_data, &[5]);
    let elements = bce_with_logits_elements(&logits, &targets).unwrap();

    let want: Vec<f64> = logits_data
        .iter()
        .zip(&targets_data)
        .map(|(x, y)| (1.0 - f64::from(*y)) * f64::from(*x) + softplus(-f64::from(*x)))
        .collect();
    assert_close(&values(&elements), &want, "unit-range violation values");

    let loss = bce_with_logits_loss(&logits, &targets).unwrap();
    loss.backward().unwrap();

    let logit_slope: Vec<f64> = logits_data
        .iter()
        .zip(&targets_data)
        .map(|(x, y)| (sigmoid(f64::from(*x)) - f64::from(*y)) / 5.0)
        .collect();

    assert_gradient(
        &gradient_values(&logits),
        &logit_slope,
        "logit slope outside [0, 1]",
    );

    // The target is differentiable too: d/dy = -x, so a mean over five elements gives -x / 5.
    let target_slope: Vec<f64> = logits_data.iter().map(|x| -f64::from(*x) / 5.0).collect();
    assert_gradient(&gradient_values(&targets), &target_slope, "target slope");

    // A NaN logit is NaN in its own element only.
    let nan_elements =
        values(&bce_with_logits_elements(&vector(&[f32::NAN, 1.0]), &vector(&[0.5, 0.5])).unwrap());
    assert!(nan_elements[0].is_nan() && nan_elements[1].is_finite());
}

#[test]
fn bce_broadcasts_logits_against_targets_with_both_gradients() {
    // [2, 1] logits against [1, 3] soft targets give [2, 3] elements; each slope sums over the
    // axis it was broadcast along.
    let logits_data = [-1.25f32, 2.0];
    let targets_data = [0.0f32, 0.3, 1.0];
    let logits = leaf(&logits_data, &[2, 1]);
    let targets = leaf(&targets_data, &[1, 3]);
    let loss = bce_with_logits_loss(&logits, &targets).unwrap();

    let mut reference = 0.0f64;
    let mut logit_slope = [0.0f64; 2];
    let mut target_slope = [0.0f64; 3];
    for (row, x) in logits_data.iter().enumerate() {
        for (column, y) in targets_data.iter().enumerate() {
            let (x, y) = (f64::from(*x), f64::from(*y));
            reference += ((1.0 - y) * softplus(x) + y * softplus(-x)) / 6.0;
            logit_slope[row] += (sigmoid(x) - y) / 6.0;
            target_slope[column] -= x / 6.0;
        }
    }

    assert_close(&values(&loss), &[reference], "broadcast bce");
    loss.backward().unwrap();
    assert_eq!(logits.grad().unwrap().shape(), [2, 1]);
    assert_eq!(targets.grad().unwrap().shape(), [1, 3]);
    assert_gradient(&gradient_values(&logits), &logit_slope, "logit slope");
    assert_gradient(&gradient_values(&targets), &target_slope, "target slope");
}

#[test]
fn class_losses_accept_an_empty_batch_with_pytorch_reductions() {
    // `none` is empty, `sum` is 0 and `mean` is 0 / 0 = NaN; `safe_mean` is the defined zero.
    let none = ClassLossOptions::default();
    let logits = leaf(&[], &[0, 3]);
    let classes = labels(&[], &[0]);
    let terms = cross_entropy_terms(&logits, &classes, &none).unwrap();
    assert_eq!(terms.losses.shape(), [0]);
    assert_eq!(terms.weights.shape(), [0]);
    assert_eq!(values(&terms.sum().unwrap()), [0.0]);
    assert!(values(&terms.mean().unwrap())[0].is_nan());
    assert_eq!(values(&terms.safe_mean().unwrap()), [0.0]);
    assert!(values(&cross_entropy_with(&logits, &classes, &none).unwrap())[0].is_nan());

    let safe = cross_entropy_with_safe_mean(&logits, &classes, &none).unwrap();
    assert_eq!(values(&safe), [0.0]);
    safe.backward().unwrap();
    assert_eq!(logits.grad().unwrap().shape(), [0, 3]);

    // The same holds with class weights and label smoothing, and with an empty trailing axis.
    let table = vector(&[1.0, 2.0, 3.0]);
    let weighted = ClassLossOptions {
        weights: Some(&table),
        label_smoothing: 0.25,
        ..none
    };
    let weighted_terms = cross_entropy_terms(&logits, &classes, &weighted).unwrap();
    assert_eq!(weighted_terms.losses.shape(), [0]);
    assert!(values(&weighted_terms.mean().unwrap())[0].is_nan());

    let trailing = matrix(&[], &[2, 3, 0]);
    let trailing_classes = labels(&[], &[2, 0]);
    let trailing_terms = cross_entropy_terms(&trailing, &trailing_classes, &none).unwrap();
    assert_eq!(trailing_terms.losses.shape(), [2, 0]);
    assert!(values(&trailing_terms.mean().unwrap())[0].is_nan());
    assert_eq!(values(&trailing_terms.safe_mean().unwrap()), [0.0]);

    // Zero classes is not a distribution: refused with the kind of every other argument error.
    let no_classes = matrix(&[], &[2, 0]);
    let error = cross_entropy_with(&no_classes, &labels(&[0, 0], &[2]), &none)
        .expect_err("zero classes must be refused");
    assert_eq!(error.kind(), ErrorKind::Execution);
    let no_axis = vector(&[1.0, 2.0]);
    assert!(nll_loss_with(&no_axis, &labels(&[0], &[1]), &none).is_err());
}

#[test]
fn class_losses_preserve_f64_scores_and_refuse_invalid_weights_and_labels() {
    let logits = leaf(&[1.0, 2.0, 3.0, 1.0, 0.0, 1.0], &[2, 3]);
    let classes = labels(&[2, 0], &[2]);
    let none = ClassLossOptions::default();

    let wide_logits = logits.detach().cast(&F64_DTYPE).unwrap();
    let loss = cross_entropy_with(&wide_logits, &classes, &none).unwrap();
    let expected = ((1.0f64.exp() + 2.0f64.exp() + 3.0f64.exp()).ln() - 3.0
        + (2.0 * 1.0f64.exp() + 1.0).ln()
        - 1.0)
        / 2.0;

    assert!((loss.item::<f64>().unwrap() - expected).abs() < 1e-14);

    let integer_logits = Tensor::from_slice(&[1i32, 2, 3, 1, 0, 1])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    assert_eq!(
        error_kind(cross_entropy_with(&integer_logits, &classes, &none)),
        ErrorKind::Dtype
    );

    // Weights remain F32, and class indices remain I64 by contract.
    let wide_table = vector(&[1.0, 1.0, 1.0]).cast(&F64_DTYPE).unwrap();
    let wide_weights = ClassLossOptions {
        weights: Some(&wide_table),
        ..none
    };
    assert!(cross_entropy_with(&logits, &classes, &wide_weights).is_err());
    let matrix_table = matrix(&[1.0; 6], &[2, 3]);
    let matrix_weights = ClassLossOptions {
        weights: Some(&matrix_table),
        ..none
    };
    assert!(cross_entropy_with(&logits, &classes, &matrix_weights).is_err());
    let narrow = Tensor::from_slice(&[2i32, 0]).unwrap();
    assert!(cross_entropy_with(&logits, &narrow, &none).is_err());

    // A failed call publishes no gradient into the leaf.
    assert!(logits.grad().is_none());
}

#[test]
fn class_weights_are_differentiable_and_labels_may_be_strided() {
    // With weights `w`, labels `y` and no smoothing the mean is `sum(w[y] l) / sum(w[y])` over
    // the nonignored samples, so a weight's slope is `sum over its samples of l / W - L w / W^2`.
    let logits_data = [0.5f32, -1.0, 2.0, 1.5, 0.25, -0.75, 0.0, 1.0, 0.5];
    let table_data = [0.5f32, 2.0, 1.25];
    let class_data = [2i64, 0, 2];
    let logits = matrix(&logits_data, &[3, 3]);
    let table = leaf(&table_data, &[3]);
    let options = ClassLossOptions {
        weights: Some(&table),
        ..ClassLossOptions::default()
    };
    let loss = cross_entropy_with(&logits, &labels(&class_data, &[3]), &options).unwrap();
    loss.backward().unwrap();

    let reference_loss = |weights: &[f64]| -> f64 {
        let (mut total, mut normalizer) = (0.0, 0.0);
        for (row, class) in class_data.iter().enumerate() {
            let data = &wide(&logits)[row * 3..row * 3 + 3];
            let log_sum = data.iter().map(|value| value.exp()).sum::<f64>().ln();
            let weight = weights[*class as usize];
            total += weight * (log_sum - data[*class as usize]);
            normalizer += weight;
        }
        total / normalizer
    };

    let point: Vec<f64> = table_data.iter().map(|value| f64::from(*value)).collect();
    assert_close(&values(&loss), &[reference_loss(&point)], "weighted mean");
    assert_gradient(
        &gradient_values(&table),
        &numeric_gradient(&reference_loss, &point),
        "class weight slope",
    );

    // A transposed (non-contiguous) label view reads in logical order.
    let strided = labels(&[2, 0, 2, 1, 1, 1], &[2, 3])
        .transpose(0, 1)
        .unwrap()
        .select(1, 0)
        .unwrap();
    assert_eq!(strided.shape(), [3]);
    let plain = labels(&[2, 0, 2], &[3]);
    let none = ClassLossOptions::default();

    let from_view = cross_entropy_with(&logits, &strided, &none).unwrap();
    let from_plain = cross_entropy_with(&logits, &plain, &none).unwrap();
    assert_eq!(values(&from_view), values(&from_plain));
}

#[test]
fn kl_broadcasts_its_operands_and_sums_their_gradients() {
    // [2, 1] log inputs against [3] targets: elements are [2, 3] and batchmean divides by 2.
    let log_data = [-0.5f32, -1.5];
    let target_data = [0.2f32, 0.0, 0.8];
    let log_input = leaf(&log_data, &[2, 1]);
    let target = leaf(&target_data, &[3]);
    let loss = kl_div_loss(&log_input, &target).unwrap();

    assert_eq!(
        kl_div_elements(&log_input, &target).unwrap().shape(),
        [2, 3]
    );

    // `0 ln 0` is the zero contribution; every other term is `y (ln y - x)`.
    let term = |x: f64, y: f64| if y == 0.0 { 0.0 } else { y * (y.ln() - x) };

    let reference: f64 = log_data
        .iter()
        .flat_map(|x| {
            target_data
                .iter()
                .map(move |y| term(f64::from(*x), f64::from(*y)))
        })
        .sum::<f64>()
        / 2.0;

    assert_close(&values(&loss), &[reference], "broadcast kl");

    loss.backward().unwrap();
    assert_eq!(log_input.grad().unwrap().shape(), [2, 1]);
    assert_eq!(target.grad().unwrap().shape(), [3]);

    // d/dx = -sum_y y / 2 for each row; d/dy = sum over rows (ln y + 1 - x) / 2, 0 where y == 0.
    let total: f64 = target_data.iter().map(|y| f64::from(*y)).sum();
    assert_close(
        &gradient_values(&log_input),
        &[-total / 2.0, -total / 2.0],
        "log input slope",
    );

    let target_slope: Vec<f64> = target_data
        .iter()
        .map(|y| {
            let y = f64::from(*y);
            if y == 0.0 {
                return 0.0;
            }
            log_data
                .iter()
                .map(|x| (y.ln() + 1.0 - f64::from(*x)) / 2.0)
                .sum()
        })
        .collect();

    assert_close(&gradient_values(&target), &target_slope, "target slope");
}
