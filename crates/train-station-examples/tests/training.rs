//! The shared training loop (normalize, linear model, MSE, backward, AdamW, clear) through four
//! updates against an f64 reference written from the equations, using only public inputs: the
//! batches the task draws and the initial values the state publishes.
mod support;

use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, ErrorKind, GeneratorState, Runtime, Tensor};
use train_station_examples::loop_policies::{NonFinitePolicy, finite_gradient_step};
use train_station_examples::losses::mse_loss;
use train_station_examples::model::FEATURES;
use train_station_examples::models::Architecture;
use train_station_examples::optimizers::{
    AdamW, AdamWSettings, clip_global_norm, gradients_of, zero_gradients,
};
use train_station_examples::run::{MICRO_BATCHES, Run, STEPS_PER_EPOCH};
use train_station_examples::store::Initializer;
use train_station_examples::training::TrainingState;

use support::{assert_close, assert_detected, bits, close, tensor, values, wide};

const BATCH: usize = 6;
const LEARNING_RATE: f64 = 0.05;
const UPDATES: u64 = 4;

#[test]
fn four_updates_match_an_f64_linear_regression_adamw_reference() {
    let mut state = TrainingState::initial(BATCH, LEARNING_RATE as f32).unwrap();
    let mean: Vec<f64> = values(&state.normalization.mean)
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let std: Vec<f64> = values(&state.normalization.std)
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let mut weight: Vec<f64> = values(state.model.weight())
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let mut bias = f64::from(values(state.model.bias())[0]);
    let (mut first_weight, mut second_weight) = ([0.0f64; FEATURES], [0.0f64; FEATURES]);
    let (mut first_bias, mut second_bias) = (0.0f64, 0.0f64);

    let settings = state.optimizer.settings();
    let (beta1, beta2, epsilon, decay) = (
        f64::from(settings.beta1),
        f64::from(settings.beta2),
        f64::from(settings.epsilon),
        f64::from(settings.weight_decay),
    );
    let mut generator =
        GeneratorState::new(state.generator.seed()).with_counter(state.generator.counter());
    let initial_weight = weight.clone();

    for step in 1..=UPDATES {
        let (inputs, targets) = state.task.batch(generator, BATCH).unwrap();
        generator = generator.advance((BATCH * FEATURES) as u64).unwrap();
        let rows = values(&inputs);
        let goals = values(&targets);

        let mut gradient_weight = [0.0f64; FEATURES];
        let (mut gradient_bias, mut loss) = (0.0f64, 0.0f64);
        for (row, goal) in rows.chunks(FEATURES).zip(&goals) {
            let normalized: Vec<f64> = row
                .iter()
                .enumerate()
                .map(|(column, &value)| (f64::from(value) - mean[column]) / std[column])
                .collect();
            let prediction: f64 = normalized
                .iter()
                .zip(&weight)
                .map(|(x, w)| x * w)
                .sum::<f64>()
                + bias;
            let error = prediction - f64::from(*goal);
            loss += error * error / BATCH as f64;
            gradient_bias += 2.0 * error / BATCH as f64;
            for (column, x) in normalized.iter().enumerate() {
                gradient_weight[column] += 2.0 * error * x / BATCH as f64;
            }
        }

        let count = i32::try_from(step).unwrap();
        let (correction1, correction2) = (1.0 - beta1.powi(count), 1.0 - beta2.powi(count));
        let adam = |parameter: &mut f64, first: &mut f64, second: &mut f64, gradient: f64| {
            *parameter *= 1.0 - LEARNING_RATE * decay;
            *first = beta1 * *first + (1.0 - beta1) * gradient;
            *second = beta2 * *second + (1.0 - beta2) * gradient * gradient;
            *parameter -=
                LEARNING_RATE / correction1 * *first / ((*second / correction2).sqrt() + epsilon);
        };

        for column in 0..FEATURES {
            adam(
                &mut weight[column],
                &mut first_weight[column],
                &mut second_weight[column],
                gradient_weight[column],
            );
        }
        adam(&mut bias, &mut first_bias, &mut second_bias, gradient_bias);

        let observed = values(&state.update().unwrap());
        assert_close(&observed, &[loss], &format!("loss of update {step}"));
        assert_close(
            &values(state.model.weight()),
            &weight,
            &format!("weight after update {step}"),
        );
        assert_close(
            &values(state.model.bias()),
            &[bias],
            &format!("bias after update {step}"),
        );
        assert_close(
            &values(&state.optimizer.first_moment()[0]),
            &first_weight,
            &format!("first moment after update {step}"),
        );
        assert_close(
            &values(&state.optimizer.first_moment()[1]),
            &[first_bias],
            "bias first moment",
        );
        assert_close(
            &values(&state.optimizer.second_moment()[0]),
            &second_weight,
            "weight second moment",
        );
        assert_close(
            &values(&state.optimizer.second_moment()[1]),
            &[second_bias],
            "bias second moment",
        );
        assert!(state.optimizer.second_moment_max().is_empty());

        for saved in state
            .optimizer
            .first_moment()
            .iter()
            .chain(state.optimizer.second_moment())
        {
            assert_eq!(
                saved.sum().unwrap().backward().unwrap_err().kind(),
                ErrorKind::Gradient,
                "optimizer state is detached"
            );
        }

        assert_eq!(state.optimizer.steps(), [step, step]);
        assert_eq!(state.generator, generator, "the key advances per batch");
        assert!(
            state.model.weight().grad().is_none(),
            "gradients are cleared"
        );
        assert!(
            state.model.bias().grad().is_none(),
            "bias gradient is cleared"
        );
    }

    assert_ne!(weight, initial_weight, "the reference actually moved");
}

/// Scalar full-batch equations, independent of the Tensor microbatch graph.
fn regression_reference(inputs: &[f64], targets: &[f64], parameters: &[f64; 3]) -> (f64, [f64; 3]) {
    let mut loss = 0.0;
    let mut gradient = [0.0; 3];

    for (row, &target) in inputs.as_chunks::<2>().0.iter().zip(targets) {
        let error = row[0] * parameters[0] + row[1] * parameters[1] + parameters[2] - target;
        loss += error * error / 7.0;

        for (index, input) in [row[0], row[1], 1.0].into_iter().enumerate() {
            gradient[index] += 2.0 * error * input / 7.0;
        }
    }

    (loss, gradient)
}

fn microbatch_backward(
    parameters: &[Tensor],
    (inputs, targets): (&Tensor, &Tensor),
    weighted: bool,
) -> f32 {
    let mut start = 0;
    let mut loss_sum = 0.0f32;

    for size in [1, 2, 4] {
        let prediction = inputs
            .narrow(0, start as i64, size)
            .unwrap()
            .matmul(&parameters[0])
            .unwrap()
            .add(&parameters[1])
            .unwrap();
        let loss = mse_loss(&prediction, &targets.narrow(0, start as i64, size).unwrap()).unwrap();
        start += size;

        let factor = if weighted {
            size as f32 / 7.0
        } else {
            1.0 / 3.0
        };

        let weighted_loss = loss.mul(&Tensor::scalar(factor).unwrap()).unwrap();
        loss_sum += values(&weighted_loss)[0];
        weighted_loss.backward().unwrap();
    }

    loss_sum
}

fn adamw_reference_step(
    state: &mut [[f64; 3]; 4],
    gradient: [f64; 3],
    (settings, step): (AdamWSettings, i32),
) {
    let [parameters, first, second, maximum] = state;
    let (beta1, beta2) = (f64::from(settings.beta1), f64::from(settings.beta2));

    for index in 0..3 {
        first[index] = beta1 * first[index] + (1.0 - beta1) * gradient[index];
        second[index] = beta2 * second[index] + (1.0 - beta2) * gradient[index].powi(2);
        maximum[index] = maximum[index].max(second[index]);
        parameters[index] *=
            1.0 - f64::from(settings.learning_rate) * f64::from(settings.weight_decay);
        parameters[index] -= f64::from(settings.learning_rate) / (1.0 - beta1.powi(step))
            * first[index]
            / ((maximum[index] / (1.0 - beta2.powi(step))).sqrt() + f64::from(settings.epsilon));
    }
}

fn weighted_updates((weighted, clipped): (bool, bool)) -> (Vec<f32>, Vec<f64>, Vec<u32>) {
    let settings = AdamWSettings {
        learning_rate: 0.03,
        beta1: 0.8,
        beta2: 0.9,
        epsilon: 0.01,
        weight_decay: 0.02,
        amsgrad: true,
    };

    let mut parameters = [
        Tensor::from_slice(&[0.5f32, -0.25])
            .unwrap()
            .reshape(&[2, 1])
            .unwrap()
            .requires_grad(true)
            .unwrap(),
        Tensor::from_slice(&[0.125f32])
            .unwrap()
            .requires_grad(true)
            .unwrap(),
    ];

    let mut optimizer = AdamW::new(settings, &parameters).unwrap();
    let mut reference_state = [[0.5f64, -0.25, 0.125], [0.0; 3], [0.0; 3], [0.0; 3]];
    let (mut observed, mut expected) = (Vec::new(), Vec::new());

    for step in 1..=4 {
        let inputs = tensor(&[7, 2], 100 + step);
        let targets = tensor(&[7, 1], 200 + step);
        let (expected_loss, mut gradient) =
            regression_reference(&wide(&inputs), &wide(&targets), &reference_state[0]);
        let loss_sum = microbatch_backward(&parameters, (&inputs, &targets), weighted);
        observed.push(loss_sum);
        expected.push(expected_loss);

        let gradients = gradients_of(&parameters);
        observed.extend(gradients.iter().flatten().flat_map(values));
        expected.extend(gradient);

        let norm = gradient
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let coefficient = (0.2 / (norm + 1e-6)).min(1.0);

        for value in &mut gradient {
            *value *= coefficient;
        }

        finite_gradient_step(NonFinitePolicy::Error, &gradients, |checked| {
            let mut checked = checked.to_vec();

            if clipped {
                let actual_norm = clip_global_norm(&mut checked, 0.2)?;
                observed.extend(values(&actual_norm));
            } else {
                observed.push(norm as f32);
            }

            observed.extend(checked.iter().flatten().flat_map(values));
            optimizer.step(&mut parameters, &checked)
        })
        .unwrap();

        expected.push(norm);
        expected.extend(gradient);

        let count = i32::try_from(step).unwrap();
        adamw_reference_step(&mut reference_state, gradient, (settings, count));

        let state = parameters
            .iter()
            .chain(optimizer.first_moment())
            .chain(optimizer.second_moment())
            .chain(optimizer.second_moment_max());

        for value in state {
            observed.extend(values(value));
        }
        expected.extend(reference_state.into_iter().flatten());

        assert_eq!(optimizer.steps(), [step, step]);

        for saved in optimizer
            .first_moment()
            .iter()
            .chain(optimizer.second_moment())
            .chain(optimizer.second_moment_max())
        {
            assert_eq!(
                saved.sum().unwrap().backward().unwrap_err().kind(),
                ErrorKind::Gradient
            );
        }

        zero_gradients(&parameters).unwrap();
        assert!(
            parameters
                .iter()
                .all(|parameter| parameter.grad().is_none())
        );
    }

    let exact = observed.iter().map(|value| value.to_bits()).collect();
    (observed, expected, exact)
}

#[test]
fn weighted_clipped_updates_match_independent_recurrence_and_worker_replay() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut baseline = None;
        let accepts = |observed: &[f32], expected: &[f64]| {
            observed.len() == expected.len()
                && observed
                    .iter()
                    .zip(expected)
                    .all(|(&value, &reference)| close(value, reference))
        };
        let mut correct = true;

        for workers in [1, 4] {
            runtime
                .reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(workers))
                .unwrap();
            let (observed, expected, exact) = weighted_updates((true, true));
            assert_close(&observed, &expected, "four weighted/clipped updates");
            correct &= accepts(&observed, &expected);
            if let Some(previous) = &baseline {
                assert_eq!(&exact, previous, "worker replay");
            }
            baseline = Some(exact);
        }

        for (fault, policy) in [
            ("equal microbatch weighting", (false, true)),
            ("clipping omitted", (true, false)),
        ] {
            let (observed, expected, _) = weighted_updates(policy);
            assert_detected(fault, (correct, accepts(&observed, &expected)));
        }
    });
}

fn training_snapshot(state: &TrainingState) -> (Vec<Vec<u32>>, Vec<u64>) {
    let values = state
        .model
        .parameters
        .iter()
        .chain([&state.normalization.mean, &state.normalization.std])
        .chain(state.optimizer.first_moment())
        .chain(state.optimizer.second_moment())
        .chain(state.optimizer.second_moment_max())
        .map(bits)
        .collect();
    (values, state.optimizer.steps().to_vec())
}

#[test]
fn training_failures_preserve_optimizer_state_and_expose_completed_draws() {
    let mut state = TrainingState::initial(4, LEARNING_RATE as f32).unwrap();
    state.update().unwrap();
    let before = training_snapshot(&state);
    let generator = state.generator;

    state.batch = 0;
    assert_eq!(state.update().err().unwrap().kind(), ErrorKind::Shape);
    assert_eq!(training_snapshot(&state), before);
    assert_eq!((state.step, state.generator), (1, generator));
    assert!(
        state
            .model
            .parameters
            .iter()
            .all(|value| value.grad().is_none())
    );

    state.batch = 4;
    state.generator = state.generator.with_counter(u64::MAX - 2);
    let exhausted = state.generator;
    assert_eq!(state.update().err().unwrap().kind(), ErrorKind::Shape);
    assert_eq!(training_snapshot(&state), before);
    assert_eq!((state.step, state.generator), (1, exhausted));
    assert!(
        state
            .model
            .parameters
            .iter()
            .all(|value| value.grad().is_none())
    );

    state.generator = generator;
    let wrong_optimizer =
        AdamW::new(state.optimizer.settings(), &state.model.parameters[..1]).unwrap();
    let original_optimizer = std::mem::replace(&mut state.optimizer, wrong_optimizer);

    let before_refusal = training_snapshot(&state);
    assert_eq!(state.update().err().unwrap().kind(), ErrorKind::Shape);
    assert_eq!(training_snapshot(&state), before_refusal);
    assert_eq!(state.step, 1);

    // The successful draw and backward precede optimizer admission; no transaction spans them.
    assert_eq!(
        state.generator,
        generator.advance((4 * FEATURES) as u64).unwrap()
    );
    assert!(
        state
            .model
            .parameters
            .iter()
            .all(|value| value.grad().is_some())
    );

    state.optimizer = original_optimizer;
    zero_gradients(&state.model.parameters).unwrap();

    let mut control = TrainingState::initial(4, LEARNING_RATE as f32).unwrap();
    control.update().unwrap();
    control.generator = state.generator;

    assert_eq!(
        bits(&state.update().unwrap()),
        bits(&control.update().unwrap())
    );
    assert_eq!(training_snapshot(&state), training_snapshot(&control));
    assert_eq!(
        (state.step, state.generator),
        (control.step, control.generator)
    );
}

#[test]
fn training_iterations_release_graphs_and_drop_releases_live_state() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let baseline = runtime.memory_stats().requested_live_bytes();
        let mut state = TrainingState::initial(4, LEARNING_RATE as f32).unwrap();
        drop(state.update().unwrap());
        let warm = runtime.memory_stats().requested_live_bytes();

        for _ in 0..12 {
            let loss = state.update().unwrap();
            assert_eq!(
                loss.backward().unwrap_err().kind(),
                ErrorKind::Gradient,
                "returned loss is detached"
            );

            drop(loss);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), warm);
            assert!(
                state
                    .model
                    .parameters
                    .iter()
                    .all(|value| value.grad().is_none())
            );
        }

        drop(state);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);
    });
}

#[test]
fn a_run_holds_gradients_only_between_backward_and_update() {
    let mut run = Run::new(Architecture::Cnn, Initializer::random(3)).unwrap();
    assert!(
        run.accumulated().is_empty(),
        "no gradient before the first batch"
    );

    run.accumulate().unwrap();
    assert_eq!(run.accumulated().len(), run.store.parameters().len());

    for _ in 1..MICRO_BATCHES {
        run.accumulate().unwrap();
    }
    run.update().unwrap();
    assert!(
        run.accumulated().is_empty(),
        "the update clears every gradient"
    );
    assert_eq!((run.step, run.optimizer.steps()[0]), (1, 1));
}

#[test]
fn whole_epochs_are_deterministic_and_prediction_changes_nothing() {
    let train = || {
        let mut run = Run::new(Architecture::Cnn, Initializer::random(3)).unwrap();
        run.train_until(1).unwrap();
        run
    };
    let (mut first, second) = (train(), train());
    assert_eq!((first.epoch, first.step), (1, STEPS_PER_EPOCH));

    let before = first.fingerprint().unwrap();
    assert_eq!(
        before,
        second.fingerprint().unwrap(),
        "the same seeds give the same bits"
    );

    first.predict().unwrap();
    assert_eq!(
        before,
        first.fingerprint().unwrap(),
        "inference mode changes no buffer"
    );
}
