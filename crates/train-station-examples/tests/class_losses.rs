//! Class-index and distribution losses: class weights, ignore mask, label smoothing, the
//! all-ignored and zero-weight policy, sanitized ignored labels, and a KL-style loss, against
//! scalar f64 references written from the definitions and central differences.
mod support;

use train_station::{CrossEntropyOptions, ErrorKind, Tensor};
use train_station_examples::losses::{
    ClassLossOptions, DEFAULT_IGNORE_INDEX, cross_entropy, cross_entropy_terms, cross_entropy_with,
    nll_loss_with,
};

use support::class_loss_reference::{Reference, reference};
use support::loss_inputs::{ROWS, labels, logits_leaf};
use support::{
    assert_close, assert_detected, assert_gradient, gradient_values, numeric_gradient, pseudo,
    values, wide,
};

#[test]
fn defaults_equal_the_plain_cross_entropy_and_the_core_operation() {
    let classes = [0i64, 3, 1];
    let logits = logits_leaf(&ROWS, &[3, 4]);
    let target = labels(&classes, &[3]);
    let options = ClassLossOptions::default();
    let composed = cross_entropy_with(&logits, &target, &options).unwrap();
    let plain = cross_entropy(&logits, &target).unwrap();

    let (_, _, mean) = reference(
        &wide(&logits),
        &Reference {
            shape: (3, 4, 1),
            classes: &classes,
            weights: None,
            ignore: None,
            smoothing: 0.0,
        },
    );

    assert_close(&values(&composed), &[mean], "default cross entropy");
    assert_close(&values(&plain), &[mean], "plain cross entropy");
    assert_close(
        &values(&logits.cross_entropy(&target).unwrap()),
        &[mean],
        "core",
    );

    composed.backward().unwrap();
    // d/dz = (softmax - onehot) / n.
    let mut expected = Vec::new();
    for (row, class) in classes.iter().enumerate() {
        let data = &wide(&logits)[row * 4..row * 4 + 4];
        let total: f64 = data.iter().map(|value| value.exp()).sum();
        expected.extend(data.iter().enumerate().map(|(column, value)| {
            (value.exp() / total - f64::from(u8::from(column as i64 == *class))) / 3.0
        }));
    }

    assert_close(&gradient_values(&logits), &expected, "default gradient");
}

/// A mean over everything the setting counts, as a function of the logits and the weights, for
/// central differences.
fn mean_of(logits: &[f64], weights: Option<&[f64]>, setting: &Reference<'_>) -> f64 {
    reference(
        logits,
        &Reference {
            weights,
            ..*setting
        },
    )
    .2
}

/// The numerator and denominator both depend on each counted class weight.
fn assert_class_weight_quotient_vjp(point: &[f64], setting: &Reference<'_>, actual: &[f32]) {
    let (_, per_weight, mean) = reference(point, setting);
    let total_weight: f64 = per_weight.iter().sum();
    let (batch, classes, positions) = setting.shape;
    let mut numerator_slope = vec![0.0; classes];
    let mut counts = vec![0.0; classes];

    for sample in 0..batch * positions {
        let label = setting.classes[sample];
        if setting.ignore == Some(label) {
            continue;
        }
        counts[label as usize] += 1.0;
        let at =
            |class| point[(sample / positions * classes + class) * positions + sample % positions];
        let maximum = (0..classes).map(at).fold(f64::NEG_INFINITY, f64::max);
        let log_sum = (0..classes)
            .map(|class| (at(class) - maximum).exp())
            .sum::<f64>()
            .ln()
            + maximum;

        for (class, slope) in numerator_slope.iter_mut().enumerate() {
            let mass = (1.0 - setting.smoothing) * f64::from(u8::from(class == label as usize))
                + setting.smoothing / classes as f64;
            *slope -= mass * (at(class) - log_sum);
        }
    }

    let analytic: Vec<_> = (0..classes)
        .map(|class| (numerator_slope[class] - mean * counts[class]) / total_weight)
        .collect();
    assert_gradient(actual, &analytic, "analytic class weight VJP");

    let missing_denominator: Vec<_> = numerator_slope
        .iter()
        .map(|slope| slope / total_weight)
        .collect();

    assert_detected(
        "detached denominator plant",
        (
            true,
            missing_denominator
                .iter()
                .zip(&analytic)
                .all(|(left, right)| {
                    (left - right).abs() <= support::GRADIENT_TOLERANCE * (1.0 + right.abs())
                }),
        ),
    );
}

#[test]
fn weights_ignore_and_smoothing_combined_match_the_definition_with_trailing_axes() {
    // [batch 3, classes 4, positions 2]; labels [3, 2]; -100 is ignored; weights include a 0.
    let data: Vec<f32> = support::pseudo(7, 24)
        .iter()
        .map(|value| value * 3.0)
        .collect();
    let classes = [0i64, 3, -100, 1, 2, 3];
    let table = [0.5f32, 2.0, 0.0, 1.5];

    for smoothing in [0.0f32, 0.1, 0.6, 1.0] {
        let logits = logits_leaf(&data, &[3, 4, 2]);
        let weights = Tensor::from_slice(&table)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let target = labels(&classes, &[3, 2]);
        let options = ClassLossOptions {
            weights: Some(&weights),
            ignore_index: Some(-100),
            label_smoothing: smoothing,
        };

        let terms = cross_entropy_terms(&logits, &target, &options).unwrap();
        let wide_table: Vec<f64> = table.iter().map(|value| f64::from(*value)).collect();

        let setting = Reference {
            shape: (3, 4, 2),
            classes: &classes,
            weights: Some(&wide_table),
            ignore: Some(-100),
            smoothing: f64::from(smoothing),
        };

        let point = wide(&logits);
        let (losses, per_weight, mean) = reference(&point, &setting);

        assert_close(&values(&terms.losses), &losses, "terms none");
        assert_close(&values(&terms.weights), &per_weight, "terms weights");
        assert_eq!(terms.losses.shape(), [3, 2]);
        assert_close(
            &values(&terms.sum().unwrap()),
            &[losses.iter().sum()],
            "sum",
        );

        let loss = terms.mean().unwrap();
        assert_close(&values(&loss), &[mean], "mean");
        assert_close(
            &values(&cross_entropy_with(&logits, &target, &options).unwrap()),
            &[mean],
            "convenience mean",
        );

        loss.backward().unwrap();
        let by_logits = numeric_gradient(
            &|logit_values| mean_of(logit_values, Some(&wide_table), &setting),
            &point,
        );
        assert_gradient(&gradient_values(&logits), &by_logits, "logit gradient");
        let by_weights = numeric_gradient(
            &|weight_values| mean_of(&point, Some(weight_values), &setting),
            &wide_table,
        );
        assert_gradient(&gradient_values(&weights), &by_weights, "weight gradient");
        assert_class_weight_quotient_vjp(&point, &setting, &gradient_values(&weights));

        // The ignored sample receives exactly zero gradient.
        let gradient = gradient_values(&logits);
        for class in 0..4 {
            assert_eq!(
                gradient[(4 + class) * 2],
                0.0,
                "ignored sample, class {class}"
            );
        }
    }
}

#[test]
fn unweighted_ignore_and_smoothing_agree_with_the_core_operation() {
    let classes = [1i64, -100, 0];

    for smoothing in [0.0f64, 0.2, 1.0] {
        let logits = logits_leaf(&ROWS[..9], &[3, 3]);
        let target = labels(&classes, &[3]);

        let options = ClassLossOptions {
            weights: None,
            ignore_index: Some(-100),
            label_smoothing: smoothing as f32,
        };

        let composed = cross_entropy_with(&logits, &target, &options).unwrap();
        let core = logits
            .cross_entropy_with(
                &target,
                CrossEntropyOptions::new()
                    .with_ignore_index(-100)
                    .with_label_smoothing(smoothing),
            )
            .unwrap();

        assert_close(
            &values(&composed),
            &values(&core)
                .iter()
                .map(|value| f64::from(*value))
                .collect::<Vec<_>>(),
            "core agreement",
        );

        let setting = Reference {
            shape: (3, 3, 1),
            classes: &classes,
            weights: None,
            ignore: Some(-100),
            smoothing,
        };

        assert_close(
            &values(&composed),
            &[reference(&wide(&logits), &setting).2],
            "reference",
        );
    }
}

#[test]
fn an_ignore_index_that_is_a_valid_class_and_the_extreme_index_work() {
    let classes = [1i64, 2, 0, 1];
    let data = &ROWS[..12];
    let logits = logits_leaf(data, &[4, 3]);
    let target = labels(&classes, &[4]);

    for ignored in [1i64, i64::MIN, i64::MAX] {
        let options = ClassLossOptions {
            ignore_index: Some(ignored),
            ..ClassLossOptions::default()
        };

        let loss = cross_entropy_with(&logits, &target, &options).unwrap();
        let setting = Reference {
            shape: (4, 3, 1),
            classes: &classes,
            weights: None,
            ignore: Some(ignored),
            smoothing: 0.0,
        };

        assert_close(
            &values(&loss),
            &[reference(&wide(&logits), &setting).2],
            "ignore index",
        );
    }
}

/// The default ignore index of PyTorch `cross_entropy`: `-100` is ignored by the default options
/// and by the plain wrapper, equal to an explicit `Some(-100)`, the definition and the core
/// operation; every other invalid label stays an `Index` error.
#[test]
fn the_default_and_the_plain_wrapper_ignore_minus_100_and_nothing_else() {
    let classes = [1i64, -100, 2];
    let target = labels(&classes, &[3]);

    let setting = Reference {
        shape: (3, 3, 1),
        classes: &classes,
        weights: None,
        ignore: Some(-100),
        smoothing: 0.0,
    };
    let explicit = ClassLossOptions {
        ignore_index: Some(-100),
        ..ClassLossOptions::default()
    };

    assert_eq!(ClassLossOptions::default().ignore_index, Some(-100));
    assert_eq!(DEFAULT_IGNORE_INDEX, -100);

    let run = |loss: &dyn Fn(&Tensor) -> Tensor| {
        let logits = logits_leaf(&ROWS[..9], &[3, 3]);
        let result = loss(&logits);
        result.backward().unwrap();
        (values(&result), gradient_values(&logits), logits)
    };
    let (named, named_gradient, logits) =
        run(&|logits| cross_entropy_with(logits, &target, &explicit).unwrap());
    let (default, default_gradient, _) =
        run(&|logits| cross_entropy_with(logits, &target, &ClassLossOptions::default()).unwrap());
    let (plain, plain_gradient, _) = run(&|logits| cross_entropy(logits, &target).unwrap());
    let (core, core_gradient, _) = run(&|logits| logits.cross_entropy(&target).unwrap());

    assert_eq!(default, named, "default equals explicit -100");
    assert_eq!(default_gradient, named_gradient);
    assert_eq!(plain, named, "plain wrapper equals explicit -100");
    assert_eq!(plain_gradient, named_gradient);
    assert_close(
        &named,
        &[reference(&wide(&logits), &setting).2],
        "definition",
    );
    assert_close(
        &plain,
        &core
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>(),
        "core control value",
    );
    assert_close(
        &plain_gradient,
        &core_gradient
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>(),
        "core control gradient",
    );
    assert_eq!(&plain_gradient[3..6], [0.0; 3], "ignored sample gradient");

    // The ignored sample's logits never reach the plain wrapper's result.
    let wild = logits_leaf(
        &[2.0, 1.0, 0.0, 9.0e4, -9.0e4, 3.0, 0.5, 0.5, -3.0],
        &[3, 3],
    );
    let wild_loss = cross_entropy(&wild, &target).unwrap();
    wild_loss.backward().unwrap();

    assert_eq!(values(&wild_loss), named, "wild ignored logits");
    assert_eq!(&gradient_values(&wild)[3..6], [0.0; 3]);

    // Trailing axes: the default options ignore -100 per position.
    let spatial = labels(&[0, -100, 1, 2, -100, 0], &[3, 2]);
    let spatial_logits = logits_leaf(&pseudo(7, 18), &[3, 3, 2]);
    let by_default =
        cross_entropy_with(&spatial_logits, &spatial, &ClassLossOptions::default()).unwrap();
    let by_name = cross_entropy_with(&spatial_logits, &spatial, &explicit).unwrap();

    assert_eq!(values(&by_default), values(&by_name), "trailing axes");

    // Anything else invalid is loud for the options and the wrapper alike, whether it is read
    // per sample or as the mean; with ignore_index None, -100 is invalid too.
    let nothing_ignored = ClassLossOptions {
        ignore_index: None,
        ..ClassLossOptions::default()
    };

    for (bad, options) in [
        (-1i64, ClassLossOptions::default()),
        (-101, ClassLossOptions::default()),
        (3, ClassLossOptions::default()),
        (i64::MIN, ClassLossOptions::default()),
        (-100, nothing_ignored),
    ] {
        let target = labels(&[1, bad, 2], &[3]);
        let logits = logits_leaf(&ROWS[..9], &[3, 3]);

        let terms = cross_entropy_terms(&logits, &target, &options).unwrap();
        let error = terms.losses.to_vec::<f32>().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Index, "terms, label {bad}");
        let error = cross_entropy_with(&logits, &target, &options)
            .and_then(|mean| mean.to_vec::<f32>())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Index, "mean, label {bad}");

        if options.ignore_index.is_some() {
            let error = cross_entropy(&logits, &target)
                .and_then(|mean| mean.to_vec::<f32>())
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Index, "plain, label {bad}");
        }
    }
}

#[test]
fn single_class_extreme_logits_and_smoothing_edges() {
    // One class: every probability is 1, the loss and the gradient are exactly 0.
    let logits = logits_leaf(&[3.0, -2.0], &[2, 1]);
    let target = labels(&[0, 0], &[2]);
    let options = ClassLossOptions {
        label_smoothing: 0.4,
        ..ClassLossOptions::default()
    };

    let loss = cross_entropy_with(&logits, &target, &options).unwrap();
    loss.backward().unwrap();

    assert_eq!(values(&loss), [0.0]);
    assert_eq!(gradient_values(&logits), [0.0, 0.0]);

    // Extreme finite logits: finite values equal to the stable f64 reference.
    let extreme = [1.0e4f32, -1.0e4, 0.0, -88.0, 88.0, 1.0e4];
    let classes = [1i64, 0];
    let logits = logits_leaf(&extreme, &[2, 3]);

    for smoothing in [0.0f32, 0.1] {
        let options = ClassLossOptions {
            label_smoothing: smoothing,
            ..ClassLossOptions::default()
        };

        let loss = cross_entropy_with(&logits, &labels(&classes, &[2]), &options).unwrap();

        let setting = Reference {
            shape: (2, 3, 1),
            classes: &classes,
            weights: None,
            ignore: None,
            smoothing: f64::from(smoothing),
        };

        let want = reference(&wide(&logits), &setting).2;
        assert!(values(&loss)[0].is_finite());
        assert_close(&values(&loss), &[want], "extreme cross entropy");
    }

    let loss = cross_entropy_with(
        &logits,
        &labels(&classes, &[2]),
        &ClassLossOptions::default(),
    )
    .unwrap();
    loss.backward().unwrap();

    let gradient = gradient_values(&logits);
    assert!(gradient.iter().all(|value| value.is_finite()));

    // (softmax - onehot) / 2. Row 0: softmax [1, 0, 0], label 1. Row 1: softmax [0, 0, 1], label 0.
    assert_close(
        &gradient,
        &[0.5, -0.5, 0.0, -0.5, 0.0, 0.5],
        "extreme gradient",
    );
}

#[test]
fn nll_of_log_softmax_is_cross_entropy_and_terms_compose_reductions() {
    let classes = [2i64, 0, 1];
    let table = Tensor::from_slice(&[1.0f32, 2.0, 0.5]).unwrap();
    let logits = logits_leaf(&ROWS[..9], &[3, 3]);
    let target = labels(&classes, &[3]);

    let options = ClassLossOptions {
        weights: Some(&table),
        label_smoothing: 0.2,
        ..ClassLossOptions::default()
    };

    let direct = cross_entropy_with(&logits, &target, &options).unwrap();
    let through = nll_loss_with(&logits.log_softmax(1).unwrap(), &target, &options).unwrap();
    assert_eq!(values(&direct), values(&through));

    let terms = cross_entropy_terms(&logits, &target, &options).unwrap();
    let total: f32 = values(&terms.weights).iter().sum();

    assert_close(
        &values(&terms.weights),
        &[0.5, 1.0, 2.0].map(f64::from),
        "per-sample weights",
    );
    assert_close(
        &values(&direct),
        &[f64::from(values(&terms.sum().unwrap())[0] / total)],
        "mean = sum / total weight",
    );
}
