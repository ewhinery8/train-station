//! Loss option policies: the class-loss mean policy (the all-ignored and zero-total-weight mean
//! is NaN by default and zero when safe, and the safe mean equals the mean wherever the total
//! weight is positive) and the infinite thresholds (Huber with a positive infinite delta and
//! smooth L1 with a positive infinite beta against the PyTorch value and slope rules).
mod support;

use train_station::Tensor;
use train_station_examples::losses::{
    ClassLossOptions, cross_entropy, cross_entropy_terms, cross_entropy_with,
    cross_entropy_with_safe_mean, huber_error, huber_loss, nll_loss_with, nll_loss_with_safe_mean,
    smooth_l1_error, smooth_l1_loss,
};

use support::class_loss_reference::{Reference, reference};
use support::loss_inputs::{ROWS, errors, labels, leaf, logits_leaf, sum_all};
use support::{assert_close, gradient_values, values, wide};

/// The value and the logit gradient of `build` over a fresh logits leaf.
fn run_mean(
    build: &dyn Fn(&Tensor) -> Result<Tensor, train_station::TensorError>,
) -> (Vec<f32>, Vec<f32>) {
    let logits = logits_leaf(&ROWS[..9], &[3, 3]);
    let loss = build(&logits).unwrap();
    loss.backward().unwrap();
    (values(&loss), gradient_values(&logits))
}

#[test]
fn all_ignored_and_zero_total_weight_mean_is_nan_by_default_and_zero_when_safe() {
    let all_ignored = labels(&[-100i64, -100, -100], &[3]);
    let (plain, plain_gradient) = run_mean(&|logits| cross_entropy(logits, &all_ignored));
    assert!(plain[0].is_nan(), "the plain wrapper is NaN too");
    assert_eq!(
        plain_gradient, [0.0; 9],
        "ignored samples have a zero gradient"
    );

    for smoothing in [0.0f32, 0.3] {
        let options = ClassLossOptions {
            label_smoothing: smoothing,
            ..ClassLossOptions::default()
        };
        let terms = |logits: &Tensor| cross_entropy_terms(logits, &all_ignored, &options);
        let logits = logits_leaf(&ROWS[..9], &[3, 3]);
        let parts = terms(&logits).unwrap();
        assert_eq!(values(&parts.losses), [0.0; 3]);
        assert_eq!(values(&parts.weights), [0.0; 3]);
        assert_eq!(values(&parts.sum().unwrap()), [0.0], "sum stays defined");

        let (mean, gradient) = run_mean(&|logits| terms(logits)?.mean());
        assert!(
            mean[0].is_nan(),
            "all-ignored mean is NaN, smoothing {smoothing}"
        );
        assert_eq!(
            gradient, [0.0; 9],
            "an ignored sample has a zero gradient, as in PyTorch"
        );

        let (direct, _) = run_mean(&|logits| cross_entropy_with(logits, &all_ignored, &options));
        assert!(direct[0].is_nan(), "cross_entropy_with is NaN too");
        let (nll, _) =
            run_mean(&|logits| nll_loss_with(&logits.log_softmax(1)?, &all_ignored, &options));
        assert!(nll[0].is_nan(), "nll_loss_with is NaN too");

        for (name, safe) in [
            (
                "terms",
                &(|scores: &Tensor| terms(scores)?.safe_mean()) as &dyn Fn(&Tensor) -> _,
            ),
            ("cross_entropy", &|scores: &Tensor| {
                cross_entropy_with_safe_mean(scores, &all_ignored, &options)
            }),
            ("nll", &|scores: &Tensor| {
                nll_loss_with_safe_mean(&scores.log_softmax(1)?, &all_ignored, &options)
            }),
        ] {
            let (loss, gradient) = run_mean(safe);
            assert_eq!(
                loss,
                [0.0],
                "safe all-ignored mean, {name}, smoothing {smoothing}"
            );
            assert_eq!(gradient, [0.0; 9], "safe gradient is 0, not NaN, {name}");
        }
    }

    // Every counted class has weight 0: the nll part vanishes (0 / 0 is NaN). With smoothing the
    // sum is still informative (other classes carry weight) and the mean is +inf; safe gives 0.
    let table = Tensor::from_slice(&[0.0f32, 1.0, 1.0]).unwrap();
    let samples = labels(&[0i64, 0, 0], &[3]);

    for smoothing in [0.0f32, 0.3] {
        let options = ClassLossOptions {
            weights: Some(&table),
            label_smoothing: smoothing,
            ..ClassLossOptions::default()
        };

        let terms = |logits: &Tensor| cross_entropy_terms(logits, &samples, &options);
        let (mean, gradient) = run_mean(&|logits| terms(logits)?.mean());

        if smoothing == 0.0 {
            assert!(mean[0].is_nan(), "0 / 0 is NaN");
        } else {
            assert_eq!(
                mean[0],
                f32::INFINITY,
                "a positive smoothed sum over 0 is +inf"
            );
        }

        assert!(
            gradient.iter().all(|value| value.is_nan()),
            "zero-weight gradient is NaN as in PyTorch, smoothing {smoothing}: {gradient:?}"
        );

        let (safe, safe_gradient) = run_mean(&|logits| terms(logits)?.safe_mean());
        assert_eq!(
            safe,
            [0.0],
            "zero total weight safe mean, smoothing {smoothing}"
        );
        assert_eq!(safe_gradient, [0.0; 9], "zero-weight safe gradient");

        let logits = logits_leaf(&ROWS[..9], &[3, 3]);
        let sum = values(&terms(&logits).unwrap().sum().unwrap());

        let setting = Reference {
            shape: (3, 3, 1),
            classes: &[0, 0, 0],
            weights: Some(&[0.0, 1.0, 1.0]),
            ignore: None,
            smoothing: f64::from(smoothing),
        };

        let (losses, _, _) = reference(&wide(&logits), &setting);
        assert_close(&sum, &[losses.iter().sum()], "sum stays defined");
        assert!(sum[0].is_finite());
    }
}

#[test]
fn the_safe_mean_equals_the_mean_wherever_the_total_weight_is_positive() {
    let classes = labels(&[0i64, -100, 2], &[3]);
    let options = ClassLossOptions::default();
    let (mean, mean_gradient) = run_mean(&|scores| cross_entropy_with(scores, &classes, &options));
    let (safe, safe_gradient) =
        run_mean(&|scores| cross_entropy_with_safe_mean(scores, &classes, &options));

    assert!(mean[0].is_finite());
    assert_eq!(mean, safe, "value, bitwise");
    assert_eq!(mean_gradient, safe_gradient, "gradient, bitwise");

    let setting = Reference {
        shape: (3, 3, 1),
        classes: &[0, -100, 2],
        weights: None,
        ignore: Some(-100),
        smoothing: 0.0,
    };

    let (_, _, expected) = reference(&wide(&logits_leaf(&ROWS[..9], &[3, 3])), &setting);
    assert_close(&mean, &[expected], "independent f64 mean");
}

#[test]
fn huber_accepts_positive_infinite_delta_as_the_quadratic_loss() {
    // PyTorch huber_loss only requires delta > 0: +inf is accepted, every finite residual is
    // quadratic (0.5 e^2, derivative e, no NaN from the unselected linear branch), and a residual
    // of +-inf is NaN in the value with the derivative +-inf (inf * (inf - inf), norm * x).
    let prediction_values = [3.0f32, -2.5, 0.0, 1.0e10, -0.25];
    let target_values = [0.0f32, 1.0, 0.0, 0.0, 4.0];
    let residuals = errors(&prediction_values, &target_values);
    let prediction = leaf(&prediction_values);
    let target = Tensor::from_slice(&target_values).unwrap();
    let each = huber_error(&prediction, &target, f32::INFINITY).unwrap();
    let half_squares: Vec<f64> = residuals.iter().map(|error| 0.5 * error * error).collect();
    assert_close(&values(&each), &half_squares, "huber +inf none");

    // The finite-delta control: a huge finite delta is the same function at these residuals.
    let control = huber_error(&prediction, &target, 3.0e38).unwrap();
    assert_close(&values(&control), &half_squares, "huber 3e38 none");
    sum_all(&each).backward().unwrap();
    assert_close(
        &gradient_values(&prediction),
        &residuals,
        "huber +inf slopes are e, finite",
    );

    // Signed seed, mean reduction and an independent 2 * e / n check.
    let seeded = leaf(&prediction_values);
    let mean = huber_loss(&seeded, &target, f32::INFINITY).unwrap();
    mean.mul(&Tensor::scalar(-2.0f32).unwrap())
        .unwrap()
        .backward()
        .unwrap();
    let expected: Vec<f64> = residuals.iter().map(|error| -2.0 * error / 5.0).collect();
    assert_close(
        &gradient_values(&seeded),
        &expected,
        "huber +inf seeded mean",
    );
    assert_close(
        &values(&mean),
        &[half_squares.iter().sum::<f64>() / 5.0],
        "huber +inf mean",
    );

    // Broadcast target, empty input.
    let broadcast = huber_error(
        &leaf(&[1.0f32, 3.0]),
        &Tensor::scalar(0.5f32).unwrap(),
        f32::INFINITY,
    )
    .unwrap();
    assert_close(&values(&broadcast), &[0.125, 3.125], "huber +inf broadcast");
    let empty = Tensor::from_slice::<f32>(&[]).unwrap();
    assert!(values(&huber_error(&empty, &empty, f32::INFINITY).unwrap()).is_empty());

    // Infinite residual: NaN value, infinite derivative, as PyTorch's kernel and backward.
    let wide_input = leaf(&[f32::INFINITY, f32::NEG_INFINITY, 1.0]);
    let zeros = Tensor::from_slice(&[0.0f32, 0.0, 0.0]).unwrap();
    let infinite = huber_error(&wide_input, &zeros, f32::INFINITY).unwrap();
    let infinite_values = values(&infinite);
    assert!(infinite_values[0].is_nan() && infinite_values[1].is_nan());
    assert_eq!(infinite_values[2], 0.5);
    sum_all(&infinite).backward().unwrap();
    assert_eq!(
        gradient_values(&wide_input),
        [f32::INFINITY, f32::NEG_INFINITY, 1.0],
        "infinite residual slopes",
    );

    // Control: a finite delta still has the clamped slope and the linear value.
    let finite = leaf(&[3.0f32]);
    let linear = huber_error(&finite, &Tensor::scalar(0.0f32).unwrap(), 2.0).unwrap();
    assert_close(&values(&linear), &[4.0], "finite delta linear branch");
    sum_all(&linear).backward().unwrap();
    assert_close(
        &gradient_values(&finite),
        &[2.0],
        "finite delta clamped slope",
    );
}

#[test]
fn smooth_l1_accepts_positive_infinite_beta_with_zero_value_and_slope() {
    // PyTorch smooth_l1_loss only requires beta >= 0: +inf is accepted, every finite residual is
    // below the threshold (value 0.5 e^2 / inf = 0, slope e / inf = 0), and a residual of +-inf is
    // NaN in the value (inf - 0.5 inf) with the derivative +-1 (the `x >= beta` branch of the
    // backward kernel, times the reduction norm).
    let prediction_values = [3.0f32, -2.5, 0.0, 1.0e10, -0.25];
    let target_values = [0.0f32, 1.0, 0.0, 0.0, 4.0];
    let prediction = leaf(&prediction_values);
    let target = Tensor::from_slice(&target_values).unwrap();
    let each = smooth_l1_error(&prediction, &target, f32::INFINITY).unwrap();
    assert_eq!(values(&each), [0.0; 5], "smooth-l1 +inf none");
    sum_all(&each).backward().unwrap();
    assert_eq!(
        gradient_values(&prediction),
        [0.0; 5],
        "smooth-l1 +inf slopes are 0, finite"
    );

    // Control: a huge finite beta is the same function at these residuals (value and slope ~ 0).
    let control = leaf(&prediction_values);
    let huge = smooth_l1_error(&control, &target, 3.0e38).unwrap();
    for (got, residual) in values(&huge)
        .iter()
        .zip(errors(&prediction_values, &target_values))
    {
        let want = 0.5 * residual * residual / 3.0e38;
        assert!(
            (f64::from(*got) - want).abs() <= 1.0e-30 + 1.0e-4 * want,
            "finite huge beta: got {got}, reference {want}"
        );
    }

    // Signed seed through the mean.
    let seeded = leaf(&prediction_values);
    let mean = smooth_l1_loss(&seeded, &target, f32::INFINITY).unwrap();
    assert_eq!(values(&mean), [0.0]);
    mean.mul(&Tensor::scalar(-2.0f32).unwrap())
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        gradient_values(&seeded),
        [0.0; 5],
        "smooth-l1 +inf seeded mean"
    );

    // Broadcast target, empty input.
    let broadcast = smooth_l1_error(
        &leaf(&[1.0f32, 3.0]),
        &Tensor::scalar(0.5f32).unwrap(),
        f32::INFINITY,
    )
    .unwrap();
    assert_eq!(values(&broadcast), [0.0, 0.0], "smooth-l1 +inf broadcast");
    let empty = Tensor::from_slice::<f32>(&[]).unwrap();
    assert!(values(&smooth_l1_error(&empty, &empty, f32::INFINITY).unwrap()).is_empty());

    // Infinite residual: NaN value, derivative +-1 (times the seed), a finite neighbor stays 0.
    let wide_input = leaf(&[f32::INFINITY, f32::NEG_INFINITY, 1.0]);
    let zeros = Tensor::from_slice(&[0.0f32, 0.0, 0.0]).unwrap();
    let infinite = smooth_l1_error(&wide_input, &zeros, f32::INFINITY).unwrap();
    let infinite_values = values(&infinite);
    assert!(infinite_values[0].is_nan() && infinite_values[1].is_nan());
    assert_eq!(infinite_values[2], 0.0);
    sum_all(&infinite).backward().unwrap();
    assert_eq!(
        gradient_values(&wide_input),
        [1.0, -1.0, 0.0],
        "infinite residual slopes"
    );

    let mean_input = leaf(&[f32::INFINITY, 1.0]);
    let mean_zero = Tensor::from_slice(&[0.0f32, 0.0]).unwrap();
    smooth_l1_loss(&mean_input, &mean_zero, f32::INFINITY)
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        gradient_values(&mean_input),
        [0.5, 0.0],
        "infinite residual mean slope is norm = 1 / n"
    );

    // Boundaries and controls: zero beta is L1, tiny and finite betas keep the definition, the
    // Huber control is unchanged.
    let l1_input = leaf(&[0.0f32, 2.0, -2.0]);
    let l1_zero = Tensor::from_slice(&[0.0f32, 0.0, 0.0]).unwrap();
    let l1 = smooth_l1_error(&l1_input, &l1_zero, 0.0).unwrap();
    assert_eq!(values(&l1), [0.0, 2.0, 2.0], "beta 0 is L1");
    sum_all(&l1).backward().unwrap();
    assert_eq!(
        gradient_values(&l1_input),
        [0.0, 1.0, -1.0],
        "beta 0 slopes"
    );
    let finite = leaf(&[3.0f32]);
    let linear = smooth_l1_error(&finite, &Tensor::scalar(0.0f32).unwrap(), 2.0).unwrap();
    assert_close(&values(&linear), &[2.0], "finite beta linear branch");
    sum_all(&linear).backward().unwrap();
    assert_close(
        &gradient_values(&finite),
        &[1.0],
        "finite beta clamped slope",
    );
    let huber_control =
        huber_error(&leaf(&[3.0f32]), &Tensor::scalar(0.0f32).unwrap(), 2.0).unwrap();
    assert_close(&values(&huber_control), &[4.0], "huber control");
}
