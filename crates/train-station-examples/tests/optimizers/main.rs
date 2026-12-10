//! Loss values and gradients, and every optimizer through four updates, against independent f64
//! references and hand-computed values; absent versus zero gradients; accumulation; clipping.
//! `clipped_adamw` is AdamW from public Tensor operations, checked for one and ten steps.
mod adagrad;
mod adam;
mod clipped_adamw;
mod rmsprop;
mod sgd;
#[path = "../support/mod.rs"]
mod support;

use train_station::{Tensor, TensorError};
use train_station_examples::optimizers::{
    Adagrad, AdagradSettings, AdamW, AdamWSettings, RmsProp, RmsPropSettings, Sgd, SgdSettings,
    clip_global_norm, gradients_of, zero_gradients,
};

use support::{
    AdamReference, SquaredDistance, adagrad_reference, adamw_reference, assert_close, bits,
    rmsprop_reference, sgd_reference, values,
};

const START: [f64; 3] = [1.0, -2.0, 0.5];
const TARGET: [f64; 3] = [0.5, -0.25, 3.0];
const UPDATES: usize = 4;
const SQUARED_DISTANCE: SquaredDistance<'static> = SquaredDistance {
    start: &START,
    target: &TARGET,
    updates: UPDATES,
};

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn single(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&value| value as f32).collect()
}

/// Runs `UPDATES` updates of `sum((w - t)^2)` and returns the weights after each.
fn run_squared_distance(
    mut step: impl FnMut(&mut [Tensor], &[Option<Tensor>]) -> Result<(), TensorError>,
) -> Vec<Vec<f32>> {
    let target = Tensor::from_slice(&single(&TARGET)).unwrap();
    let mut parameters = [leaf(&single(&START))];
    let mut history = Vec::new();

    for _ in 0..UPDATES {
        parameters[0]
            .sub(&target)
            .unwrap()
            .square()
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        let gradients = gradients_of(&parameters);
        step(&mut parameters, &gradients).unwrap();

        assert_eq!(
            bits(&parameters[0].grad().expect("step preserves gradient")),
            bits(gradients[0].as_ref().unwrap()),
            "every optimizer preserves the exact published gradient"
        );
        zero_gradients(&parameters).unwrap();
        history.push(values(&parameters[0]));
    }

    history
}

fn compare(actual: &[Vec<f32>], reference: &[Vec<f64>], name: &str) {
    assert_eq!(actual.len(), reference.len());
    for (update, (got, want)) in actual.iter().zip(reference).enumerate() {
        assert_close(got, want, &format!("{name} update {}", update + 1));
    }
}

#[test]
fn sgd_momentum_and_nesterov_match_the_reference_and_hand_values() {
    for nesterov in [false, true] {
        let settings = SgdSettings {
            learning_rate: 0.1,
            momentum: 0.9,
            nesterov,
        };
        let template = [leaf(&single(&START))];
        let mut sgd = Sgd::new(settings, &template).unwrap();
        let actual = run_squared_distance(|parameters, gradients| sgd.step(parameters, gradients));
        let reference = sgd_reference(&SQUARED_DISTANCE, (0.1, 0.9, nesterov));
        compare(
            &actual,
            &reference,
            if nesterov { "nesterov" } else { "momentum" },
        );
    }

    // Hand check on w = 1, target 0 (gradient 2w): 0.8, 0.46, 0.062.
    let mut sgd = Sgd::new(
        SgdSettings {
            learning_rate: 0.1,
            momentum: 0.9,
            nesterov: false,
        },
        &[leaf(&[1.0])],
    )
    .unwrap();
    let mut parameters = [leaf(&[1.0])];
    let mut seen = Vec::new();

    for _ in 0..3 {
        parameters[0]
            .square()
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        let gradients = gradients_of(&parameters);
        sgd.step(&mut parameters, &gradients).unwrap();
        zero_gradients(&parameters).unwrap();
        seen.push(values(&parameters[0])[0]);
    }

    assert_close(&seen, &[0.8, 0.46, 0.062], "hand-computed momentum");
}

#[test]
fn adamw_and_amsgrad_match_the_reference_including_bias_correction() {
    for amsgrad in [false, true] {
        let settings = AdamWSettings {
            learning_rate: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            amsgrad,
        };
        let mut adam = AdamW::new(settings, &[leaf(&single(&START))]).unwrap();
        let actual = run_squared_distance(|parameters, gradients| adam.step(parameters, gradients));
        let reference = adamw_reference(
            &SQUARED_DISTANCE,
            &AdamReference {
                learning_rate: 0.1,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                weight_decay: 0.01,
                amsgrad,
            },
        );
        compare(
            &actual,
            &reference,
            if amsgrad { "amsgrad" } else { "adamw" },
        );

        assert_eq!(adam.steps(), [UPDATES as u64]);
    }
}

#[test]
fn amsgrad_differs_from_adam_once_the_second_moment_shrinks() {
    // The gradient shrinks from 2 to 0.2 to 0.02; AMSGrad keeps the earlier larger maximum.
    let reference = |amsgrad| {
        let mut weight = 1.0f64;
        let (mut first, mut second, mut maximum) = (0.0f64, 0.0f64, 0.0f64);
        for (step, gradient) in [2.0f64, 0.2, 0.02].into_iter().enumerate() {
            let step = (step + 1) as i32;
            first = 0.9 * first + 0.1 * gradient;
            second = 0.5 * second + 0.5 * gradient * gradient;
            maximum = maximum.max(second);
            let used = if amsgrad { maximum } else { second };
            weight -= 0.1 / (1.0 - 0.9f64.powi(step)) * first
                / ((used / (1.0 - 0.5f64.powi(step))).sqrt() + 1e-8);
        }
        weight
    };

    let run = |amsgrad| {
        let settings = AdamWSettings {
            learning_rate: 0.1,
            beta1: 0.9,
            beta2: 0.5,
            epsilon: 1e-8,
            weight_decay: 0.0,
            amsgrad,
        };
        let mut parameters = [leaf(&[1.0])];
        let mut adam = AdamW::new(settings, &parameters).unwrap();

        for gradient in [2.0f32, 0.2, 0.02] {
            adam.step(
                &mut parameters,
                &[Some(Tensor::from_slice(&[gradient]).unwrap())],
            )
            .unwrap();
        }

        values(&parameters[0])[0]
    };

    for amsgrad in [false, true] {
        assert_close(&[run(amsgrad)], &[reference(amsgrad)], "shrinking gradient");
    }

    assert!(
        (run(true) - run(false)).abs() > 1e-3,
        "the maximum must change the step"
    );
}

#[test]
fn rmsprop_and_adagrad_match_the_reference() {
    let mut rmsprop = RmsProp::new(
        RmsPropSettings {
            learning_rate: 0.1,
            alpha: 0.9,
            epsilon: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
        },
        &[leaf(&single(&START))],
    )
    .unwrap();
    let actual = run_squared_distance(|parameters, gradients| rmsprop.step(parameters, gradients));
    compare(
        &actual,
        &rmsprop_reference(&SQUARED_DISTANCE, (0.1, 0.9, 1e-8)),
        "rmsprop",
    );

    let mut adagrad = Adagrad::new(
        AdagradSettings {
            learning_rate: 0.5,
            lr_decay: 0.0,
            initial_accumulator_value: 0.0,
            weight_decay: 0.0,
            epsilon: 1e-10,
        },
        &[leaf(&single(&START))],
    )
    .unwrap();
    let actual = run_squared_distance(|parameters, gradients| adagrad.step(parameters, gradients));
    compare(
        &actual,
        &adagrad_reference(&SQUARED_DISTANCE, (0.5, 1e-10)),
        "adagrad",
    );
}

#[test]
fn absent_gradients_skip_and_zero_gradients_update() {
    let settings = SgdSettings {
        learning_rate: 0.1,
        momentum: 0.9,
        nesterov: false,
    };
    let mut parameters = [leaf(&[1.0]), leaf(&[1.0])];
    let mut sgd = Sgd::new(settings, &parameters).unwrap();
    let two = || Some(Tensor::from_slice(&[2.0f32]).unwrap());

    sgd.step(&mut parameters, &[two(), two()]).unwrap();
    assert_close(&values(&parameters[1]), &[0.8], "after the first update");
    let velocity_before = bits(&sgd.velocity()[1]);

    sgd.step(&mut parameters, &[two(), None]).unwrap();
    assert_eq!(
        values(&parameters[1]),
        [0.8],
        "an absent gradient leaves the parameter"
    );
    assert_eq!(
        bits(&sgd.velocity()[1]),
        velocity_before,
        "and its velocity"
    );

    sgd.step(
        &mut parameters,
        &[two(), Some(Tensor::zeros(&[1]).unwrap())],
    )
    .unwrap();
    assert_close(
        &values(&parameters[1]),
        &[0.62],
        "a zero gradient still coasts",
    );

    // AdamW: absent keeps the step count; zero advances it, decays moments and decays weights.
    let adam_settings = AdamWSettings {
        learning_rate: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.1,
        amsgrad: false,
    };
    let mut parameters = [leaf(&[1.0]), leaf(&[1.0])];
    let mut adam = AdamW::new(adam_settings, &parameters).unwrap();

    adam.step(&mut parameters, &[two(), None]).unwrap();
    assert_eq!(adam.steps(), [1, 0]);
    assert_eq!(values(&parameters[1]), [1.0]);

    adam.step(
        &mut parameters,
        &[two(), Some(Tensor::zeros(&[1]).unwrap())],
    )
    .unwrap();
    assert_eq!(adam.steps(), [2, 1]);
    // One zero-gradient update: decay 1 - 0.1 * 0.1 = 0.99, moments stay 0, update 0 / (0 + eps).
    assert_close(
        &values(&parameters[1]),
        &[0.99],
        "weight decay applies to a zero gradient",
    );
}

#[test]
fn optimizer_state_is_detached_and_updates_do_not_record() {
    let mut parameters = [leaf(&[1.0, 2.0])];
    let mut adam = AdamW::new(
        AdamWSettings {
            learning_rate: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            amsgrad: false,
        },
        &parameters,
    )
    .unwrap();

    parameters[0]
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    let gradients = gradients_of(&parameters);
    adam.step(&mut parameters, &gradients).unwrap();

    for state in adam.first_moment().iter().chain(adam.second_moment()) {
        let error = state.sum().unwrap().backward().err().unwrap();
        assert_eq!(
            error.kind(),
            train_station::ErrorKind::Gradient,
            "state is untracked"
        );
    }

    // The updated leaf is still a leaf and records the next forward pass.
    parameters[0]
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert!(parameters[0].grad().is_some());
}

#[test]
fn accumulation_with_full_batch_weights_equals_the_full_batch_gradient() {
    let inputs = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let targets = Tensor::from_slice(&[2.0f32, 4.0, 7.0]).unwrap();
    let weight = leaf(&[1.0]);
    let total = Tensor::scalar(3.0f32).unwrap();
    for (start, length) in [(0, 2), (2, 1)] {
        let errors = inputs
            .narrow(0, start, length)
            .unwrap()
            .mul(&weight)
            .unwrap()
            .sub(&targets.narrow(0, start, length).unwrap())
            .unwrap();
        errors
            .square()
            .unwrap()
            .sum()
            .unwrap()
            .div(&total)
            .unwrap()
            .backward()
            .unwrap();
    }

    // Full batch: 2 * mean(e * x) with e = [-1, -2, -4], x = [1, 2, 3] -> -34 / 3.
    assert_close(
        &values(&weight.grad().unwrap()),
        &[-34.0 / 3.0],
        "accumulated gradient",
    );
    weight.zero_grad().unwrap();
    assert!(weight.grad().is_none());
}

#[test]
fn global_norm_clipping_scales_all_gradients_together() {
    let mut gradients = [
        Some(Tensor::from_slice(&[3.0f32, 0.0]).unwrap()),
        None,
        Some(Tensor::from_slice(&[4.0f32]).unwrap()),
    ];
    let norm = clip_global_norm(&mut gradients, 1.0).unwrap();
    assert_close(&values(&norm), &[5.0], "global norm");
    let coefficient = 1.0 / (5.0 + 1e-6);
    assert_close(
        &values(gradients[0].as_ref().unwrap()),
        &[3.0 * coefficient, 0.0],
        "first",
    );
    assert_close(
        &values(gradients[2].as_ref().unwrap()),
        &[4.0 * coefficient],
        "third",
    );
    assert!(gradients[1].is_none(), "an absent gradient stays absent");

    let before = bits(gradients[0].as_ref().unwrap());
    clip_global_norm(&mut gradients, 10.0).unwrap();
    assert_eq!(
        bits(gradients[0].as_ref().unwrap()),
        before,
        "norm below max: scale exactly 1"
    );

    let mut none: [Option<Tensor>; 1] = [None];
    assert_eq!(values(&clip_global_norm(&mut none, 1.0).unwrap()), [0.0]);
}
