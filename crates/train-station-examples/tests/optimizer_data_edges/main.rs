//! Edge cases of the optimizers, the seeded stream and sampler, the data helpers, the loop
//! policies and the shared training update: refused steps change nothing, failed draws reserve
//! nothing, and boundary values behave as stated.
mod adagrad;
mod adam;
#[path = "../support/mod.rs"]
mod support;

use train_station::{ErrorKind, GeneratorState, IntegerRange, Tensor, TensorError};
use train_station_examples::ExampleError;
use train_station_examples::data::{Sampler, Stream, accuracy, max_difference, rows};
use train_station_examples::loop_policies::{
    EarlyStopping, NonFinitePolicy, StepOutcome, Verdict, finite_gradient_step, gradients_finite,
};
use train_station_examples::optimizers::{
    Adagrad, AdagradSettings, AdamW, AdamWSettings, RmsProp, RmsPropSettings, Sgd, SgdSettings,
    clip_global_norm,
};
use train_station_examples::training::TrainingState;

use support::{bits, values};

type Step = Box<dyn FnMut(&mut [Tensor], &[Option<Tensor>]) -> Result<(), TensorError>>;
type Maker = fn(&[Tensor]) -> Result<Step, TensorError>;

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn grad(values: &[f32]) -> Option<Tensor> {
    Some(Tensor::from_slice(values).unwrap())
}

fn kind<T>(result: Result<T, TensorError>) -> ErrorKind {
    result.err().expect("the call must fail").kind()
}

fn adam_settings(amsgrad: bool) -> AdamWSettings {
    AdamWSettings {
        learning_rate: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.1,
        amsgrad,
    }
}

/// Each optimizer as a boxed step that owns it.
fn makers() -> Vec<(&'static str, Maker)> {
    fn sgd(parameters: &[Tensor]) -> Result<Step, TensorError> {
        let settings = SgdSettings {
            learning_rate: 0.1,
            momentum: 0.9,
            nesterov: true,
        };
        let mut optimizer = Sgd::new(settings, parameters)?;
        Ok(Box::new(move |parameters, gradients| {
            optimizer.step(parameters, gradients)
        }))
    }

    fn adamw(parameters: &[Tensor]) -> Result<Step, TensorError> {
        let mut optimizer = AdamW::new(adam_settings(true), parameters)?;
        Ok(Box::new(move |parameters, gradients| {
            optimizer.step(parameters, gradients)
        }))
    }

    fn rmsprop(parameters: &[Tensor]) -> Result<Step, TensorError> {
        let settings = RmsPropSettings {
            learning_rate: 0.1,
            alpha: 0.9,
            epsilon: 1e-8,
            weight_decay: 0.25,
            momentum: 0.5,
            centered: true,
        };
        let mut optimizer = RmsProp::new(settings, parameters)?;
        Ok(Box::new(move |parameters, gradients| {
            optimizer.step(parameters, gradients)
        }))
    }

    fn adagrad(parameters: &[Tensor]) -> Result<Step, TensorError> {
        let settings = AdagradSettings {
            learning_rate: 0.1,
            lr_decay: 0.5,
            initial_accumulator_value: 0.25,
            weight_decay: 0.25,
            epsilon: 1e-8,
        };
        let mut optimizer = Adagrad::new(settings, parameters)?;
        Ok(Box::new(move |parameters, gradients| {
            optimizer.step(parameters, gradients)
        }))
    }

    vec![
        ("sgd", sgd),
        ("adamw", adamw),
        ("rmsprop", rmsprop),
        ("adagrad", adagrad),
    ]
}

fn parameters() -> [Tensor; 2] {
    [leaf(&[1.0, 2.0]), leaf(&[3.0, 4.0, 5.0])]
}

#[test]
fn rmsprop_rejects_negative_and_nan_settings_and_accepts_reference_boundaries() {
    let settings = RmsPropSettings {
        learning_rate: 0.1,
        alpha: 0.75,
        epsilon: 0.01,
        weight_decay: 0.25,
        momentum: 0.5,
        centered: true,
    };

    for index in 0..5 {
        for invalid in [-1.0, f32::NEG_INFINITY, f32::NAN] {
            let mut bad = settings;
            match index {
                0 => bad.learning_rate = invalid,
                1 => bad.alpha = invalid,
                2 => bad.epsilon = invalid,
                3 => bad.weight_decay = invalid,
                _ => bad.momentum = invalid,
            }
            assert_eq!(kind(RmsProp::new(bad, &parameters())), ErrorKind::Shape);
        }
    }

    for value in [0.0, -0.0, 1.0, 2.0, f32::INFINITY] {
        let boundary = RmsPropSettings {
            learning_rate: value,
            alpha: value,
            epsilon: value,
            weight_decay: value,
            momentum: value,
            ..settings
        };
        assert_eq!(RmsProp::new(boundary, &[]).unwrap().settings(), boundary);
    }
}

fn all_bits(parameters: &[Tensor]) -> Vec<Vec<u32>> {
    parameters.iter().map(bits).collect()
}

#[test]
fn a_refused_step_changes_no_parameter_or_state() {
    let wide = |values: &[f64]| Some(Tensor::from_slice(values).unwrap());

    for (name, make) in makers() {
        // Reference: one good update on fresh parameters and a fresh optimizer.
        let good = || [grad(&[0.5, -1.0]), grad(&[2.0, 0.5, 1.0])];
        let mut fresh = parameters();
        make(&fresh).unwrap()(&mut fresh, &good()).unwrap();

        let mut current = parameters();
        let mut step = make(&current).unwrap();
        let start = all_bits(&current);
        let mut extra = [leaf(&[1.0, 2.0]), leaf(&[3.0, 4.0, 5.0]), leaf(&[6.0])];
        let refused = [
            // The first gradient is valid and must not be applied before a later one fails.
            ("missing slot", vec![grad(&[0.5, -1.0])], ErrorKind::Shape),
            (
                "one-element gradient would broadcast",
                vec![grad(&[0.5, -1.0]), grad(&[1.0])],
                ErrorKind::Shape,
            ),
            (
                "rank mismatch",
                vec![
                    grad(&[0.5, -1.0]),
                    Some(
                        Tensor::from_slice(&[2.0f32, 0.5, 1.0])
                            .unwrap()
                            .reshape(&[3, 1])
                            .unwrap(),
                    ),
                ],
                ErrorKind::Shape,
            ),
            (
                "F64 gradient first",
                vec![wide(&[0.5, -1.0]), grad(&[2.0, 0.5, 1.0])],
                ErrorKind::Dtype,
            ),
            (
                "F64 gradient last",
                vec![grad(&[0.5, -1.0]), wide(&[2.0, 0.5, 1.0])],
                ErrorKind::Dtype,
            ),
        ];

        for (case, gradients, want) in refused {
            let result = step(&mut current, &gradients);
            assert_eq!(kind(result), want, "{name}: {case}");
            assert_eq!(all_bits(&current), start, "{name}: {case}: parameters");
        }

        // State built for two parameters, stepped with three: refused, not truncated.
        let three = [grad(&[0.5, -1.0]), grad(&[2.0, 0.5, 1.0]), grad(&[1.0])];
        assert_eq!(
            kind(step(&mut extra, &three)),
            ErrorKind::Shape,
            "{name}: state count"
        );
        assert_eq!(extra[2].to_vec::<f32>().unwrap(), [6.0], "{name}: extra");

        // The refusals left the optimizer state alone: the next good step equals a fresh one.
        step(&mut current, &good()).unwrap();
        assert_eq!(all_bits(&current), all_bits(&fresh), "{name}: state");

        // A parameter that is not F32 is refused when the optimizer is built.
        let double = [Tensor::from_slice(&[1.0f64]).unwrap()];
        assert_eq!(
            kind(make(&double)),
            ErrorKind::Dtype,
            "{name}: F64 parameter"
        );
    }
}

#[test]
fn empty_parameter_lists_and_empty_parameters_step() {
    for (name, make) in makers() {
        let mut none: [Tensor; 0] = [];
        make(&none).unwrap()(&mut none, &[]).unwrap();
        let mut empty = [leaf(&[]), leaf(&[1.0])];
        make(&empty).unwrap()(&mut empty, &[grad(&[]), grad(&[1.0])]).unwrap();
        assert_eq!(empty[0].shape(), &[0], "{name}");
        assert!(values(&empty[1])[0] < 1.0, "{name}: the other updates");
    }
}

#[test]
fn clipping_refuses_bad_limits_and_dtypes_before_touching_gradients() {
    let fresh = || [grad(&[3.0, 4.0]), grad(&[1.0])];
    let start = all_bits(&fresh().map(|gradient| gradient.unwrap()));

    for max_norm in [f32::NAN, -1.0, f32::NEG_INFINITY] {
        let mut gradients = fresh();
        assert_eq!(
            kind(clip_global_norm(&mut gradients, max_norm)),
            ErrorKind::Shape
        );
        let now = all_bits(&gradients.map(|gradient| gradient.unwrap()));
        assert_eq!(now, start, "max_norm {max_norm}");
    }

    for bad in [
        Tensor::from_slice(&[1.0f64, 2.0]).unwrap(),
        Tensor::from_slice(&[1i32, 2]).unwrap(),
    ] {
        let mut gradients = [grad(&[3.0, 4.0]), Some(bad)];
        let error = clip_global_norm(&mut gradients, 1.0);
        assert_eq!(kind(error), ErrorKind::Dtype);
        assert_eq!(bits(gradients[0].as_ref().unwrap()), start[0]);
    }

    // An infinite limit scales by exactly one; zero is a valid limit; empty gradients add nothing.
    let mut gradients = fresh();
    let norm = clip_global_norm(&mut gradients, f32::INFINITY).unwrap();
    assert_eq!(values(&norm), [(26.0f32).sqrt()]);
    assert_eq!(bits(gradients[0].as_ref().unwrap()), start[0]);
    let mut with_empty = [Some(Tensor::zeros(&[0]).unwrap()), grad(&[3.0, 4.0])];
    assert_eq!(
        values(&clip_global_norm(&mut with_empty, 10.0).unwrap()),
        [5.0]
    );
    assert_eq!(with_empty[0].as_ref().unwrap().shape(), &[0]);
}

#[test]
fn adamw_state_lists_must_agree_with_the_step_counts() {
    let state = |count: usize| -> Vec<Tensor> { (0..count).map(|_| leaf(&[0.0])).collect() };
    let build = |amsgrad: bool, steps: usize, first: usize, second: usize, maximum: usize| {
        AdamW::from_parts(
            adam_settings(amsgrad),
            vec![0; steps],
            [state(first), state(second), state(maximum)],
        )
        .map(|_| ())
    };

    assert!(build(true, 2, 2, 2, 2).is_ok());
    assert!(build(false, 2, 2, 2, 0).is_ok());
    assert!(build(false, 0, 0, 0, 0).is_ok());

    for (case, result) in [
        ("short first moment", build(false, 2, 1, 2, 0)),
        ("long second moment", build(false, 2, 2, 3, 0)),
        ("AMSGrad without maxima", build(true, 2, 2, 2, 0)),
        ("maxima without AMSGrad", build(false, 2, 2, 2, 2)),
        ("short maxima", build(true, 2, 2, 2, 1)),
    ] {
        assert_eq!(kind(result), ErrorKind::Shape, "{case}");
    }
}

#[test]
fn a_failed_draw_reserves_nothing_and_a_successful_one_reserves_its_samples() {
    let mut stream = Stream::new(7);
    let start = stream.key();
    let bad_range = IntegerRange::new(3, 3);

    assert_eq!(kind(stream.normal(&[4], -1.0)), ErrorKind::Shape);
    assert_eq!(kind(stream.normal(&[4], f32::NAN)), ErrorKind::Shape);
    assert_eq!(kind(stream.integers(&[4], bad_range)), ErrorKind::Shape);
    assert_eq!(kind(stream.uniform(&[usize::MAX, 2])), ErrorKind::Shape);
    assert_eq!(stream.key(), start, "refused draws leave the key");

    // The next good draw is the first draw of a fresh stream.
    let first = stream.uniform(&[3]).unwrap();
    assert_eq!(bits(&first), bits(&Stream::new(7).uniform(&[3]).unwrap()));
    assert_eq!(stream.key().counter(), 3);

    // Zero-sample draws and permutations of 0 or 1 reserve nothing; a permutation of n
    // reserves n - 1 counters.
    stream.uniform(&[0, 5]).unwrap();
    stream.normal(&[2, 0], 1.0).unwrap();
    stream.permutation(0).unwrap();
    assert_eq!(stream.permutation(1).unwrap().to_vec::<i64>().unwrap(), [0]);
    assert_eq!(stream.key().counter(), 3);
    let order = stream.permutation(8).unwrap().to_vec::<i64>().unwrap();
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..8).collect::<Vec<_>>());
    assert_eq!(stream.key().counter(), 10);

    // A restored key continues the stream exactly.
    let mut restored = Stream::from_key(stream.key());
    assert_eq!(
        bits(&restored.normal(&[5], 2.0).unwrap()),
        bits(&stream.normal(&[5], 2.0).unwrap())
    );
}

#[test]
fn counter_exhaustion_is_refused_without_moving_the_key() {
    let key = GeneratorState::new(1).with_counter(u64::MAX - 2);
    let mut stream = Stream::from_key(key);

    assert_eq!(kind(stream.uniform(&[4])), ErrorKind::Shape);
    assert_eq!(kind(stream.permutation(10)), ErrorKind::Shape);
    assert_eq!(stream.key(), key);

    // What fits still draws.
    stream.uniform(&[2]).unwrap();
    assert_eq!(stream.key().counter(), u64::MAX);
}

#[test]
fn sampler_boundaries_cover_empty_single_and_exact_batches() {
    let mut empty = Sampler::new(2, 0, 3);
    assert_eq!((empty.batches_per_epoch(), empty.batch()), (0, 1));
    assert!(empty.epoch().unwrap().is_empty());
    assert_eq!(empty.key().counter(), 0, "no samples, no shuffle");

    // A zero batch is clamped to one row; a single sample is one batch.
    let mut single = Sampler::new(2, 1, 0);
    let batches = single.epoch().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].to_vec::<i64>().unwrap(), [0]);
    assert_eq!(single.key().counter(), 0);

    // A batch equal to the sample count is one batch holding every row once.
    let mut exact = Sampler::new(2, 5, 5);
    let batches = exact.epoch().unwrap();
    assert_eq!(batches.len(), 1);
    let mut all = batches[0].to_vec::<i64>().unwrap();
    all.sort_unstable();
    assert_eq!(all, [0, 1, 2, 3, 4]);

    // The batches gather rows of a table in the order drawn.
    let table = Tensor::from_slice(&[10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0])
        .unwrap()
        .reshape(&[3, 2])
        .unwrap();
    let index = Tensor::from_slice(&[2i64, 0]).unwrap();
    assert_eq!(
        values(&rows(&table, &index).unwrap()),
        [14.0, 15.0, 10.0, 11.0]
    );
}

#[test]
fn data_helpers_reduce_in_one_read_and_refuse_mismatched_operands() {
    let logits = Tensor::from_slice(&[0.1f32, 0.9, 0.5, 0.5, 2.0, 1.0])
        .unwrap()
        .reshape(&[3, 2])
        .unwrap();
    let labels = |values: &[i64]| Tensor::from_slice(values).unwrap();

    // Row 1 is a tie: arg-max takes the first class.
    assert_eq!(accuracy(&logits, &labels(&[1, 0, 0])).unwrap(), 1.0);
    assert_eq!(accuracy(&logits, &labels(&[1, 1, 1])).unwrap(), 1.0 / 3.0);

    // An empty batch has no fraction: the mean of nothing is NaN, as in PyTorch.
    let none = Tensor::zeros(&[0, 3]).unwrap();
    assert!(accuracy(&none, &labels(&[])).unwrap().is_nan());
    assert_eq!(
        kind(accuracy(&logits, &labels(&[0, 1]))),
        ErrorKind::Shape,
        "label count mismatch"
    );

    let left = Tensor::from_slice(&[1.0f32, f32::NAN]).unwrap();
    let right = Tensor::from_slice(&[0.5f32, 0.0]).unwrap();
    assert!(
        max_difference(&left, &right).unwrap().is_nan(),
        "NaN propagates"
    );
    assert_eq!(max_difference(&right, &right).unwrap(), 0.0);
    let short = Tensor::from_slice(&[0.5f32, 0.0, 1.0]).unwrap();
    assert_eq!(kind(max_difference(&right, &short)), ErrorKind::Shape);
}

#[test]
fn loop_policy_boundaries_hold() {
    // An improvement must beat best - min_delta strictly; equality does not count.
    let mut stopper = EarlyStopping::new(2, 0.5).unwrap();
    assert_eq!(stopper.observe(2.0), Verdict::Improved);
    assert_eq!(stopper.observe(1.5), Verdict::Waiting);
    assert_eq!(stopper.observe(1.6), Verdict::Stop);

    // Past the limit it keeps stopping until a real improvement resets the count.
    assert_eq!(stopper.observe(1.9), Verdict::Stop);
    assert_eq!((stopper.stale(), stopper.observed()), (3, 4));
    assert_eq!(stopper.observe(1.0), Verdict::Improved);
    assert_eq!((stopper.best(), stopper.stale()), (Some(1.0), 0));

    // Patience one stops on the first miss; an improving run never stops.
    let mut strict = EarlyStopping::new(1, 0.0).unwrap();
    assert_eq!(strict.observe(1.0), Verdict::Improved);
    assert_eq!(strict.observe(0.5), Verdict::Improved);
    assert_eq!(strict.observe(0.5), Verdict::Stop);

    // An update's own failure surfaces as a tensor error and is never reported as applied.
    let gradients = [grad(&[1.0, 2.0])];
    let failed = finite_gradient_step(NonFinitePolicy::Error, &gradients, |_| {
        Err(TensorError::new(ErrorKind::Shape, "the update failed"))
    });
    assert!(matches!(failed, Err(ExampleError::Tensor(_))));

    // The update sees the very gradients checked; empty tensors and absent slots are finite.
    let mut seen = Vec::new();
    let outcome = finite_gradient_step(NonFinitePolicy::Error, &gradients, |checked| {
        seen = bits(checked[0].as_ref().unwrap());
        Ok(())
    })
    .unwrap();
    assert_eq!(outcome, StepOutcome::Applied);
    assert_eq!(seen, bits(gradients[0].as_ref().unwrap()));
    assert!(gradients_finite(&[grad(&[]), None]).unwrap());
    assert!(!gradients_finite(&[grad(&[1.0]), grad(&[0.0, f32::INFINITY])]).unwrap());
}

#[test]
fn a_training_update_needs_samples_and_a_refusal_changes_nothing() {
    let mut state = TrainingState::initial(0, 0.05).unwrap();
    let weight = bits(state.model.weight());
    let generator = state.generator;

    assert_eq!(kind(state.update()), ErrorKind::Shape);
    assert_eq!(state.step, 0);
    assert_eq!(state.generator, generator);
    assert_eq!(bits(state.model.weight()), weight);
    assert_eq!(state.optimizer.steps(), [0, 0]);

    state.batch = 4;
    assert!(values(&state.update().unwrap())[0].is_finite());
    assert_eq!(state.step, 1);
}
