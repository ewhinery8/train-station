//! Training-loop policies the application owns: early stopping, the nonfinite-gradient policy
//! (a bad update changes no parameter or optimizer state), global-norm clipping edge cases and
//! gradient accumulation over unequal microbatches, against independent f64 references.
mod support;

use train_station::Tensor;
use train_station_examples::ExampleError;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::loop_policies::{
    EarlyStopping, NonFinitePolicy, StepOutcome, Verdict, finite_gradient_step, gradients_finite,
};
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::{
    AdamW, AdamWSettings, clip_global_norm, gradients_of, zero_gradients,
};
use train_station_examples::store::{Builder, Initializer};

use support::{
    assert_close, assert_detected, assert_gradient, bits, gradient_values, tensor, values, wide,
};

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn grad(values: &[f32]) -> Option<Tensor> {
    Some(Tensor::from_slice(values).unwrap())
}

fn adamw(parameters: &[Tensor]) -> AdamW {
    AdamW::new(
        AdamWSettings {
            learning_rate: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            amsgrad: true,
        },
        parameters,
    )
    .unwrap()
}

/// Every bit the optimizer and the parameters hold.
fn snapshot(parameters: &[Tensor], optimizer: &AdamW) -> (Vec<Vec<u32>>, Vec<u64>) {
    let state = parameters
        .iter()
        .chain(optimizer.first_moment())
        .chain(optimizer.second_moment())
        .chain(optimizer.second_moment_max())
        .map(bits)
        .collect();
    (state, optimizer.steps().to_vec())
}

#[test]
fn early_stopping_counts_consecutive_epochs_without_a_finite_improvement() {
    let mut stopper = EarlyStopping::new(3, 0.01).unwrap();
    let observed = [
        (1.0, Verdict::Improved),
        (0.9, Verdict::Improved),
        // 0.895 is lower, but by less than min_delta: it does not count.
        (0.895, Verdict::Waiting),
        (0.95, Verdict::Waiting),
        (0.7, Verdict::Improved),
        (0.7, Verdict::Waiting),
        // A diverged epoch is never the best; it counts against patience.
        (f32::NAN, Verdict::Waiting),
        (f32::NEG_INFINITY, Verdict::Stop),
    ];

    for (epoch, (metric, want)) in observed.into_iter().enumerate() {
        assert_eq!(stopper.observe(metric), want, "epoch {epoch}");
    }

    assert_eq!(stopper.best(), Some(0.7));
    assert_eq!(stopper.stale(), 3);
    assert_eq!(stopper.observed(), 8);

    // A first epoch that is not finite leaves no best at all.
    let mut diverged = EarlyStopping::new(1, 0.0).unwrap();
    assert_eq!(diverged.observe(f32::NAN), Verdict::Stop);
    assert_eq!(diverged.best(), None);

    for (patience, delta) in [(0, 0.0), (1, -0.1), (1, f32::NAN), (1, f32::INFINITY)] {
        assert!(EarlyStopping::new(patience, delta).is_err());
    }
}

#[test]
fn a_nonfinite_gradient_changes_no_parameter_or_optimizer_state() {
    for (name, bad) in [
        ("NaN", f32::NAN),
        ("+inf", f32::INFINITY),
        ("-inf", f32::NEG_INFINITY),
    ] {
        let mut parameters = [leaf(&[1.0, -2.0, 0.5]), leaf(&[0.25])];
        let mut optimizer = adamw(&parameters);

        // One good update first, so the moments and counts are not trivially zero.
        let good = [grad(&[0.5, -0.5, 1.0]), grad(&[2.0])];

        let outcome = finite_gradient_step(NonFinitePolicy::Skip, &good, |gradients| {
            optimizer.step(&mut parameters, gradients)
        })
        .unwrap();
        assert_eq!(outcome, StepOutcome::Applied);

        let before = snapshot(&parameters, &optimizer);
        assert_eq!(before.1, [1, 1]);

        // The bad element is in the second parameter; the first one is perfectly finite.
        let poisoned = [grad(&[0.5, -0.5, 1.0]), grad(&[bad])];
        assert!(!gradients_finite(&poisoned).unwrap());

        let mut called = false;
        let skipped = finite_gradient_step(NonFinitePolicy::Skip, &poisoned, |gradients| {
            called = true;
            optimizer.step(&mut parameters, gradients)
        })
        .unwrap();

        assert_eq!(skipped, StepOutcome::Skipped, "{name}");
        assert!(!called, "{name}: the update closure never ran");
        assert_eq!(snapshot(&parameters, &optimizer), before, "{name}: skip");

        let error = finite_gradient_step(NonFinitePolicy::Error, &poisoned, |gradients| {
            optimizer.step(&mut parameters, gradients)
        })
        .err()
        .unwrap();

        assert!(
            matches!(error, ExampleError::Check(_)),
            "{name}: error policy"
        );
        assert_eq!(snapshot(&parameters, &optimizer), before, "{name}: error");

        // The planted fault: stepping without the check writes the value into the state.
        let mut doomed = [leaf(&[1.0, -2.0, 0.5]), leaf(&[0.25])];
        let mut doomed_optimizer = adamw(&doomed);
        doomed_optimizer.step(&mut doomed, &poisoned).unwrap();

        assert_detected(
            &format!("{name} gradient stepped without the check"),
            (
                snapshot(&parameters, &optimizer) == before,
                snapshot(&doomed, &doomed_optimizer).0
                    == snapshot(&[leaf(&[1.0, -2.0, 0.5]), leaf(&[0.25])], &adamw(&doomed)).0,
            ),
        );

        // A later finite gradient is applied normally.
        let resumed = finite_gradient_step(NonFinitePolicy::Skip, &good, |gradients| {
            optimizer.step(&mut parameters, gradients)
        })
        .unwrap();
        assert_eq!(resumed, StepOutcome::Applied);
        assert_eq!(optimizer.steps(), [2, 2]);
    }
}

#[test]
fn skipping_a_bad_batch_equals_a_run_that_never_saw_it() {
    let good = [
        [grad(&[0.5, -0.5, 1.0]), grad(&[2.0])],
        [grad(&[-1.0, 0.25, 0.0]), grad(&[0.5])],
    ];

    let bad = [grad(&[f32::NAN, 1.0, 1.0]), grad(&[1.0])];

    let run = |batches: &[&[Option<Tensor>; 2]]| {
        let mut parameters = [leaf(&[1.0, -2.0, 0.5]), leaf(&[0.25])];
        let mut optimizer = adamw(&parameters);

        for gradients in batches {
            finite_gradient_step(NonFinitePolicy::Skip, *gradients, |gradients| {
                optimizer.step(&mut parameters, gradients)
            })
            .unwrap();
        }

        snapshot(&parameters, &optimizer)
    };

    assert_eq!(
        run(&[&good[0], &bad, &good[1]]),
        run(&[&good[0], &good[1]]),
        "the skipped update leaves no trace, not even a step count"
    );
}

#[test]
fn a_real_backward_pass_that_overflows_is_caught_before_clipping_and_the_step() {
    // d sqrt(w) / dw = 1 / (2 sqrt(w)) is infinite at w = 0: the gradient comes from backward.
    let mut parameters = [leaf(&[0.0, 4.0])];
    parameters[0]
        .sqrt()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut gradients = gradients_of(&parameters);
    assert_eq!(values(gradients[0].as_ref().unwrap())[0], f32::INFINITY);
    assert!(!gradients_finite(&gradients).unwrap());

    // Clipping first would not repair it: the infinite norm gives coefficient 0, so the
    // infinite element becomes inf * 0 = NaN and the finite one is silently zeroed.
    let mut clipped = gradients.clone();
    let norm = clip_global_norm(&mut clipped, 1.0).unwrap();
    assert_eq!(values(&norm), [f32::INFINITY]);

    let damaged = values(clipped[0].as_ref().unwrap());
    assert!(damaged[0].is_nan() && damaged[1] == 0.0, "{damaged:?}");

    let mut optimizer = adamw(&parameters);
    let before = snapshot(&parameters, &optimizer);

    let outcome = finite_gradient_step(NonFinitePolicy::Skip, &gradients, |gradients| {
        let mut gradients = gradients.to_vec();
        clip_global_norm(&mut gradients, 1.0)?;
        optimizer.step(&mut parameters, &gradients)
    })
    .unwrap();

    assert_eq!(outcome, StepOutcome::Skipped);
    assert_eq!(snapshot(&parameters, &optimizer), before);

    // The application clears the gradients itself.
    zero_gradients(&parameters).unwrap();
    assert!(parameters[0].grad().is_none());
    gradients.clear();

    // Absent gradients and an empty set are finite; the check reads one Bool for any count.
    assert!(gradients_finite(&[None, grad(&[1.0])]).unwrap());
    assert!(gradients_finite(&[]).unwrap());
}

#[test]
fn clipping_edge_cases_zero_norm_threshold_and_scale() {
    // Zero norm: no division by zero; the gradients keep their exact bits.
    let mut zeros = [grad(&[0.0, 0.0]), None, grad(&[0.0])];
    let before = bits(zeros[0].as_ref().unwrap());
    let norm = clip_global_norm(&mut zeros, 1.0).unwrap();
    assert_eq!(values(&norm), [0.0]);
    assert_eq!(bits(zeros[0].as_ref().unwrap()), before);
    assert!(zeros[1].is_none());

    // Above the threshold: the scaled global norm is max_norm * norm / (norm + 1e-6).
    let mut above = [grad(&[6.0, 0.0]), grad(&[8.0])];
    let norm = clip_global_norm(&mut above, 2.5).unwrap();
    assert_close(&values(&norm), &[10.0], "norm before clipping");

    let scaled: f64 = above
        .iter()
        .flatten()
        .flat_map(wide)
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let want = 2.5 * 10.0 / (10.0 + 1e-6);

    assert!((scaled - want).abs() < 1e-6 * want, "{scaled} vs {want}");

    // Below the threshold: exactly one, bit for bit (already tested), also for a lone tensor.
    let mut below = [grad(&[0.3, -0.4])];
    let kept = bits(below[0].as_ref().unwrap());
    clip_global_norm(&mut below, 0.5001).unwrap();
    assert_eq!(bits(below[0].as_ref().unwrap()), kept, "norm 0.5 <= 0.5001");

    // At the threshold the 1e-6 guard in the denominator scales by slightly less than one.
    clip_global_norm(&mut below, 0.5).unwrap();
    let at = values(below[0].as_ref().unwrap());
    assert!(at[0] < 0.3 && at[0] > 0.3 - 1e-5, "{at:?}");

    // max_norm = 0 zeroes every gradient; the reported norm is still the true norm.
    let mut zeroed = [grad(&[3.0, 4.0])];
    let norm = clip_global_norm(&mut zeroed, 0.0).unwrap();
    assert_close(&values(&norm), &[5.0], "norm with max_norm 0");
    assert_eq!(values(zeroed[0].as_ref().unwrap()), [0.0, 0.0]);

    // One NaN makes every gradient NaN: clipping must come after the finite check.
    let mut poisoned = [grad(&[f32::NAN, 1.0]), grad(&[2.0])];
    clip_global_norm(&mut poisoned, 1.0).unwrap();
    assert!(poisoned.iter().flatten().flat_map(values).all(f32::is_nan));
}

#[test]
fn unequal_microbatches_weighted_by_size_equal_the_full_batch_gradient() {
    // A linear layer 3 -> 2 with bias and the mean squared error over all N * 2 elements.
    // Microbatches of 1, 2 and 4 of N = 7 samples; each microbatch loss is its mean times
    // size / N, so the accumulated gradient is the full-batch gradient.
    let inputs = tensor(&[7, 3], 71);
    let targets = tensor(&[7, 2], 72);

    let accumulate = |weighted: bool| -> (Vec<f32>, Vec<f32>) {
        let mut builder = Builder::new(Initializer::random(5));
        let layer = Linear::new(
            &mut builder,
            "fit",
            LinearShape {
                input: 3,
                output: 2,
                bias: true,
            },
        )
        .unwrap();
        let mut store = builder.finish();
        store
            .assign(vec![tensor(&[2, 3], 73), tensor(&[2], 74)])
            .unwrap();

        let mut start = 0;
        for size in [1usize, 2, 4] {
            let prediction = layer
                .forward(&store, &inputs.narrow(0, start as i64, size).unwrap())
                .unwrap();
            let loss =
                mse_loss(&prediction, &targets.narrow(0, start as i64, size).unwrap()).unwrap();
            start += size;

            let factor = if weighted {
                size as f32 / 7.0
            } else {
                1.0 / 3.0
            };

            loss.mul(&Tensor::scalar(factor).unwrap())
                .unwrap()
                .backward()
                .unwrap();
        }
        (
            gradient_values(&store.parameters()[0]),
            gradient_values(&store.parameters()[1]),
        )
    };

    // f64 reference of the full-batch gradient: 2 / (N * 2) * errors^T x and its column sums.
    let (rows, goals) = (wide(&inputs), wide(&targets));
    let (weights, biases) = (wide(&tensor(&[2, 3], 73)), wide(&tensor(&[2], 74)));

    let mut weight_gradient = vec![0.0; 6];
    let mut bias_gradient = vec![0.0; 2];

    for sample in 0..7 {
        for unit in 0..2 {
            let prediction: f64 = (0..3)
                .map(|k| rows[sample * 3 + k] * weights[unit * 3 + k])
                .sum::<f64>()
                + biases[unit];

            let error = 2.0 * (prediction - goals[sample * 2 + unit]) / 14.0;
            bias_gradient[unit] += error;

            for k in 0..3 {
                weight_gradient[unit * 3 + k] += error * rows[sample * 3 + k];
            }
        }
    }

    let (weighted_w, weighted_b) = accumulate(true);
    assert_gradient(&weighted_w, &weight_gradient, "accumulated weight gradient");
    assert_gradient(&weighted_b, &bias_gradient, "accumulated bias gradient");

    // The planted fault: averaging the microbatch means by microbatch count over-weights the
    // one-sample batch and does not equal the full-batch gradient.
    let (naive_w, _) = accumulate(false);

    assert_detected(
        "unweighted microbatch means",
        (
            support::close_to(&weighted_w, &weight_gradient),
            support::close_to(&naive_w, &weight_gradient),
        ),
    );
}
