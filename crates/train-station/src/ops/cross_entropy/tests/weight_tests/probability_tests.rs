//! Demand subsets and native-compatible probability target derivatives.

use super::{
    CLASSES, LOGITS, PROBABILITIES, REDUCTIONS, ROWS, WEIGHTS, assert_close, log_softmax, numbers,
    tensor,
};
use crate::ops::cross_entropy::{CrossEntropy, CrossEntropyOptions, LossReduction};
use crate::{BackwardOptions, ErrorKind, Tensor};

pub(super) fn oracle(
    weights: Option<&[f64]>,
    smoothing: f64,
    (reduction, seeds): (LossReduction, &[f64]),
) -> (Vec<f64>, Vec<f64>) {
    let mut targets = vec![0.0; ROWS * CLASSES];
    let mut classes = vec![0.0; CLASSES];
    for row in 0..ROWS {
        let seed = if reduction == LossReduction::None {
            seeds[row]
        } else {
            seeds[0]
        };
        let scale = if reduction == LossReduction::Mean {
            seed / ROWS as f64
        } else {
            seed
        };

        let logged = log_softmax(&LOGITS[row * CLASSES..(row + 1) * CLASSES]);
        for class in 0..CLASSES {
            let index = row * CLASSES + class;
            let contribution = -scale * logged[class];
            targets[index] =
                contribution * weights.map_or(1.0, |weights| weights[class]) * (1.0 - smoothing);
            classes[class] += contribution
                * (PROBABILITIES[index] * (1.0 - smoothing) + smoothing / CLASSES as f64);
        }
    }

    (targets, classes)
}

#[test]
fn probability_gradients_follow_each_requested_input_subset() {
    for mask in 1..8 {
        for reduction in REDUCTIONS {
            let logits = tensor::<f64>(&LOGITS, &[ROWS, CLASSES])
                .requires_grad(mask & 1 != 0)
                .unwrap();
            let target = tensor::<f64>(&PROBABILITIES, &[ROWS, CLASSES])
                .requires_grad(mask & 2 != 0)
                .unwrap();
            let weight = tensor::<f64>(&WEIGHTS, &[CLASSES])
                .requires_grad(mask & 4 != 0)
                .unwrap();
            let options = CrossEntropyOptions::new()
                .with_reduction(reduction)
                .with_label_smoothing(0.3);

            let loss = logits
                .cross_entropy_weighted_with(&target, &weight, options)
                .unwrap();
            let seeds = if reduction == LossReduction::None {
                vec![0.5, -0.75, 1.25]
            } else {
                vec![-0.75]
            };

            loss.backward_with(BackwardOptions {
                seed: Some(tensor::<f64>(&seeds, loss.shape())),
                retain: false,
            })
            .unwrap();

            let (target_gradient, weight_gradient) =
                oracle(Some(&WEIGHTS), 0.3, (reduction, &seeds));

            for (operand, expected, bit) in
                [(&target, target_gradient, 2), (&weight, weight_gradient, 4)]
            {
                if mask & bit != 0 {
                    assert_close(&numbers::<f64>(&operand.grad().unwrap()), &expected, 1e-12);
                } else {
                    assert!(operand.grad().is_none());
                }
            }

            assert_eq!(logits.grad().is_some(), mask & 1 != 0);
        }
    }
}

#[test]
fn probability_save_plan_keeps_only_requested_product_factors() {
    use crate::gradtrack::{
        Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedValue,
    };

    let options = CrossEntropyOptions::new();
    let source = tensor::<f64>(&LOGITS, &[ROWS, CLASSES]);
    let target = tensor::<f64>(&PROBABILITIES, &[ROWS, CLASSES]);
    let weight = tensor::<f64>(&WEIGHTS, &[CLASSES]);
    let plan = CrossEntropy::REQUESTED.unwrap();

    for ordinal in [1, 2] {
        let ordinals = [ordinal];
        let demand = RequestedInputs::from_ordinals(&ordinals);
        assert_eq!(
            (plan.save)(&options, demand, SavedOrigin::output(1)),
            SaveKind::None
        );

        let mut saves = Vec::new();
        for (index, input) in [&source, &target, &weight].into_iter().enumerate() {
            let origin = SavedOrigin::input(index);
            let expected = if index == ordinal {
                SaveKind::None
            } else {
                SaveKind::Tensor
            };
            assert_eq!((plan.save)(&options, demand, origin), expected);
            saves.push(if expected == SaveKind::Tensor {
                SavedValue::from_value(input.value(), origin)
            } else {
                SavedValue::from_layout(input.layout().clone(), origin, input.dtype().identity())
            });
        }
        let seeds = [Tensor::scalar(-0.75f64).unwrap()];
        let actual = (plan.vjp)(&options, RequestedVjp::new(demand, &saves, &seeds)).unwrap();
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].input_ordinal, ordinal);

        let (target_gradient, weight_gradient) =
            oracle(Some(&WEIGHTS), 0.0, (LossReduction::Mean, &[-0.75]));
        let expected = if ordinal == 1 {
            target_gradient
        } else {
            weight_gradient
        };
        assert_close(&numbers::<f64>(&actual[0].gradient), &expected, 1e-12);
    }
}

#[test]
fn legacy_probability_vjp_returns_target_and_weight_gradients() {
    use crate::gradtrack::{SavedOrigin, SavedValue};

    let source = tensor::<f64>(&LOGITS, &[ROWS, CLASSES]);
    let target = tensor::<f64>(&PROBABILITIES, &[ROWS, CLASSES]);
    let weight = tensor::<f64>(&WEIGHTS, &[CLASSES]);
    let options = CrossEntropyOptions::new().with_label_smoothing(0.3);

    let (_, statistics) = source
        .apply_inputs(CrossEntropy(options), &[&target, &weight])
        .unwrap();
    let saves = [
        SavedValue::from_value(source.value(), SavedOrigin::input(0)),
        SavedValue::from_value(target.value(), SavedOrigin::input(1)),
        SavedValue::from_value(weight.value(), SavedOrigin::input(2)),
        SavedValue::from_value(statistics.value(), SavedOrigin::output(1)),
    ];

    let actual = crate::ops::cross_entropy::backward::run(
        options,
        &saves,
        &[Tensor::scalar(-0.75f64).unwrap()],
    )
    .unwrap();

    assert_eq!(actual.len(), 3);
    let (target_gradient, weight_gradient) =
        oracle(Some(&WEIGHTS), 0.3, (LossReduction::Mean, &[-0.75]));

    assert_close(&numbers::<f64>(&actual[1]), &target_gradient, 1e-12);
    assert_close(&numbers::<f64>(&actual[2]), &weight_gradient, 1e-12);
}

#[test]
fn index_target_refuses_a_tracked_weight_unless_gradient_recording_is_disabled() {
    let source = tensor::<f32>(&LOGITS, &[ROWS, CLASSES]);
    let weight = tensor::<f32>(&WEIGHTS, &[CLASSES])
        .requires_grad(true)
        .unwrap();

    for target in [
        Tensor::from_slice(&[0i64, 1, 2]).unwrap(),
        Tensor::from_slice(&[0u8, 1, 2]).unwrap(),
    ] {
        for smoothing in [0.0, 0.3, 1.0] {
            let options = CrossEntropyOptions::new().with_label_smoothing(smoothing);

            let error = source
                .cross_entropy_weighted_with(&target, &weight, options)
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Gradient);

            let _guard = crate::no_grad();
            let loss = source
                .cross_entropy_weighted_with(&target, &weight, options)
                .unwrap();
            assert!(loss.to_vec::<f32>().unwrap()[0].is_finite());
        }
    }
}

#[test]
fn spatial_probability_gradients_accept_strided_operands_and_seed() {
    let source = tensor::<f64>(&LOGITS, &[ROWS, CLASSES])
        .transpose(0, 1)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let target = tensor::<f64>(&PROBABILITIES, &[ROWS, CLASSES])
        .transpose(0, 1)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = tensor::<f64>(&[9.0, 0.5, 2.0, 1.0, 0.25, 9.0], &[6])
        .narrow(0, 1, CLASSES)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = tensor::<f64>(&[0.5, 99.0, -0.75, 99.0, 1.25, 99.0], &[ROWS, 2])
        .transpose(0, 1)
        .unwrap()
        .narrow(0, 0, 1)
        .unwrap();

    let loss = source
        .cross_entropy_weighted_with(
            &target,
            &weight,
            CrossEntropyOptions::new()
                .with_reduction(LossReduction::None)
                .with_label_smoothing(0.3),
        )
        .unwrap();

    loss.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    let (expected_target, expected_weight) = oracle(
        Some(&WEIGHTS),
        0.3,
        (LossReduction::None, &[0.5, -0.75, 1.25]),
    );

    let spatial: Vec<f64> = (0..CLASSES)
        .flat_map(|class| {
            let expected = &expected_target;
            (0..ROWS).map(move |row| expected[row * CLASSES + class])
        })
        .collect();

    assert_close(&numbers::<f64>(&target.grad().unwrap()), &spatial, 1e-12);
    assert_close(
        &numbers::<f64>(&weight.grad().unwrap()),
        &expected_weight,
        1e-12,
    );
}

#[test]
fn rank_one_probability_weight_gradient_keeps_the_class_axis() {
    let source = tensor::<f64>(&[0.0, 0.0], &[2]);
    let target = tensor::<f64>(&[0.25, 0.75], &[2])
        .requires_grad(true)
        .unwrap();
    let weight = tensor::<f64>(&[0.5, 2.0], &[2])
        .requires_grad(true)
        .unwrap();

    for reduction in REDUCTIONS {
        let loss = source
            .cross_entropy_weighted_with(
                &target,
                &weight,
                CrossEntropyOptions::new().with_reduction(reduction),
            )
            .unwrap();

        loss.backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(-0.75f64).unwrap()),
            retain: false,
        })
        .unwrap();

        let contribution = -0.75 * 2.0f64.ln();
        assert_close(
            &numbers::<f64>(&target.grad().unwrap()),
            &[contribution * 0.5, contribution * 2.0],
            1e-12,
        );
        assert_close(
            &numbers::<f64>(&weight.grad().unwrap()),
            &[contribution * 0.25, contribution * 0.75],
            1e-12,
        );

        target.zero_grad().unwrap();
        weight.zero_grad().unwrap();
    }
}

#[test]
fn empty_probability_gradients_write_zero_weight_contributions() {
    for shape in [&[0, 4][..], &[2, 0][..]] {
        for reduction in REDUCTIONS {
            let source = tensor::<f64>(&[], shape);
            let target = tensor::<f64>(&[], shape).requires_grad(true).unwrap();
            let weight = tensor::<f64>(&vec![1.0; shape[1]], &[shape[1]])
                .requires_grad(true)
                .unwrap();

            let loss = source
                .cross_entropy_weighted_with(
                    &target,
                    &weight,
                    CrossEntropyOptions::new().with_reduction(reduction),
                )
                .unwrap();

            loss.backward_with(BackwardOptions {
                seed: Some(loss.ones_like().unwrap()),
                retain: false,
            })
            .unwrap();

            assert!(numbers::<f64>(&target.grad().unwrap()).is_empty());
            assert_eq!(numbers::<f64>(&weight.grad().unwrap()), vec![0.0; shape[1]]);
        }
    }
}
