//! A recurrent classifier built from the shared GRU and LSTM blocks against an independent f64
//! reference:
//! whole-sequence loss and parameter gradients for a GRU and an LSTM, three SGD updates,
//! truncated versus full history, graph ownership across batches, planted faults and the
//! generated delayed-recall and repeating-token tasks.
mod support;

use train_station::{Runtime, Tensor, default_runtime};
use train_station_examples::data::Stream;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::recurrent::{CellShape, GruCell, LstmCell, LstmState};
use train_station_examples::losses::cross_entropy;
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::tasks::{
    REPEAT_CONTEXT, REPEAT_PERIOD, SIGNAL_CLASSES, repeats, signals,
};

use support::{
    assert_close, assert_detected, assert_gradient, bits, filled, numeric_gradient, tensor, values,
    wide,
};

/// Steps before the first element use these cell parameters instead of the live ones.
type Frozen<'a> = Option<(usize, &'a [Vec<f64>])>;

const BATCH: usize = 2;
const FEATURES: usize = 3;
const HIDDEN: usize = 4;
const GRU: usize = 1;
const LSTM: usize = 2;
const LABELS: [i64; BATCH] = [1, 0];

/// A cell of one kind plus the affine head, as the `models` tutorial composes them.
struct Net {
    gru: Option<GruCell>,
    lstm: Option<LstmCell>,
    head: Linear,
}

fn net(kind: usize) -> (Net, Parameters) {
    let mut builder = Builder::new(Initializer::random(1));
    let shape = CellShape {
        input: FEATURES,
        hidden: HIDDEN,
    };

    let (gru, lstm) = if kind == GRU {
        (
            Some(GruCell::new(&mut builder, "cell", shape).unwrap()),
            None,
        )
    } else {
        (
            None,
            Some(LstmCell::new(&mut builder, "cell", shape).unwrap()),
        )
    };

    let head = Linear::new(
        &mut builder,
        "head",
        LinearShape {
            input: HIDDEN,
            output: SIGNAL_CLASSES,
            bias: true,
        },
    )
    .unwrap();
    let mut store = builder.finish();
    filled(&mut store, 10 * kind as u64);

    (Net { gru, lstm, head }, store)
}

/// Logits `[2, 2]` of a `[2, T, 3]` sequence; the state is detached before each step in `cuts`.
fn forward((net, store): (&Net, &Parameters), sequence: &Tensor, cuts: &[usize]) -> Tensor {
    let steps = sequence.shape()[1];
    let mut state = LstmState::zeros(BATCH, HIDDEN).unwrap();

    for step in 0..steps {
        if cuts.contains(&step) {
            state = state.detach();
        }
        let input = sequence.select(1, step as i64).unwrap();
        if let Some(cell) = &net.gru {
            state.hidden = cell.forward(store, (&input, &state.hidden)).unwrap();
        }
        if let Some(cell) = &net.lstm {
            state = cell.forward(store, (&input, &state)).unwrap();
        }
    }

    net.head.forward(store, &state.hidden).unwrap()
}

fn loss((net, store): (&Net, &Parameters), sequence: &Tensor, cuts: &[usize]) -> Tensor {
    cross_entropy(
        &forward((net, store), sequence, cuts),
        &Tensor::from_slice(&LABELS).unwrap(),
    )
    .unwrap()
}

/// Cell parameter count for the kind (the rest of the list is the head).
fn cell_tensors(kind: usize) -> usize {
    if kind == GRU { 4 } else { 3 }
}

/// f64 loss for flat parameters `point` split by `lengths`. Steps before `frozen.0` use the
/// cell parameters `frozen.1` instead (the history a detached state hides from the gradient).
fn reference_loss(
    kind: usize,
    (point, lengths): (&[f64], &[usize]),
    (sequence, frozen): (&[f64], Frozen<'_>),
) -> f64 {
    let mut offset = 0;
    let parameters: Vec<Vec<f64>> = lengths
        .iter()
        .map(|&length| {
            offset += length;
            point[offset - length..offset].to_vec()
        })
        .collect();

    let steps = sequence.len() / (BATCH * FEATURES);
    let mut state = (vec![0.0; BATCH * HIDDEN], vec![0.0; BATCH * HIDDEN]);
    let cell = cell_tensors(kind);

    for step in 0..steps {
        let x: Vec<f64> = (0..BATCH)
            .flat_map(|row| {
                let start = (row * steps + step) * FEATURES;
                sequence[start..start + FEATURES].to_vec()
            })
            .collect();
        let used = match frozen {
            Some((cut, base)) if step < cut => base,
            _ => &parameters[..cell],
        };
        support::references::step_reference(kind, used, (&x, &mut state));
    }

    let (weight, bias) = (&parameters[cell], &parameters[cell + 1]);
    let mut total = 0.0;
    for row in 0..BATCH {
        let logits: Vec<f64> = (0..SIGNAL_CLASSES)
            .map(|class| {
                bias[class]
                    + (0..HIDDEN)
                        .map(|unit| state.0[row * HIDDEN + unit] * weight[class * HIDDEN + unit])
                        .sum::<f64>()
            })
            .collect();
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = top
            + logits
                .iter()
                .map(|value| (value - top).exp())
                .sum::<f64>()
                .ln();

        total -= logits[LABELS[row] as usize] - log_sum;
    }

    total / BATCH as f64
}

fn flat(store: &Parameters) -> (Vec<f64>, Vec<usize>) {
    let parameters = store.parameters();
    (
        parameters.iter().flat_map(wide).collect(),
        parameters.iter().map(Tensor::numel).collect(),
    )
}

fn gradient_values(store: &Parameters) -> Vec<f32> {
    store
        .gradients()
        .iter()
        .flat_map(|gradient| values(gradient.as_ref().expect("every parameter is used")))
        .collect()
}

#[test]
fn gru_and_lstm_sequence_loss_and_every_parameter_gradient_match_f64() {
    for kind in [GRU, LSTM] {
        let (net, store) = net(kind);
        let sequence = tensor(&[BATCH, 4, FEATURES], 7);
        let value = loss((&net, &store), &sequence, &[]);
        value.backward().unwrap();
        let (point, lengths) = flat(&store);
        let data = wide(&sequence);
        let function =
            |parameters: &[f64]| reference_loss(kind, (parameters, &lengths), (&data, None));

        assert_close(
            &values(&value),
            &[function(&point)],
            "sequence cross-entropy loss",
        );
        assert_gradient(
            &gradient_values(&store),
            &numeric_gradient(&function, &point),
            "every shared parameter gradient",
        );
    }
}

#[test]
fn three_sgd_updates_of_each_recurrent_classifier_match_an_f64_trajectory() {
    for kind in [GRU, LSTM] {
        let (net, mut store) = net(kind);
        let sequence = tensor(&[BATCH, 4, FEATURES], 8);
        let data = wide(&sequence);
        let (mut reference, lengths) = flat(&store);

        let mut optimizer = Sgd::new(
            SgdSettings {
                learning_rate: 0.4,
                momentum: 0.0,
                nesterov: false,
            },
            store.parameters(),
        )
        .unwrap();
        let mut losses = Vec::new();

        for _ in 0..3 {
            let value = loss((&net, &store), &sequence, &[]);
            losses.push(values(&value)[0]);
            value.backward().unwrap();
            let gradients = store.gradients();
            optimizer.step(store.parameters_mut(), &gradients).unwrap();
            store.zero_gradients().unwrap();

            let function =
                |parameters: &[f64]| reference_loss(kind, (parameters, &lengths), (&data, None));
            let gradient = numeric_gradient(&function, &reference);
            for (parameter, slope) in reference.iter_mut().zip(gradient) {
                *parameter -= 0.4 * slope;
            }
        }

        let actual: Vec<f32> = store.parameters().iter().flat_map(values).collect();
        assert_close(&actual, &reference, "parameters after three updates");

        assert!(
            losses[2] < losses[0],
            "the three updates reduce the loss: {losses:?}"
        );
    }
}

#[test]
fn truncated_history_changes_gradients_exactly_as_the_frozen_prefix_reference_says() {
    for kind in [GRU, LSTM] {
        let (net, store) = net(kind);
        let steps = 6;
        let sequence = tensor(&[BATCH, steps, FEATURES], 9);
        let data = wide(&sequence);
        let (point, lengths) = flat(&store);
        let cell = cell_tensors(kind);
        let base: Vec<Vec<f64>> = lengths
            .iter()
            .scan(0, |offset, &length| {
                *offset += length;
                Some(point[*offset - length..*offset].to_vec())
            })
            .take(cell)
            .collect();

        // Full history, then the state detached before step 3 on the same parameters.
        loss((&net, &store), &sequence, &[]).backward().unwrap();
        let full = gradient_values(&store);
        store.zero_gradients().unwrap();
        let leaf = sequence.detach().requires_grad(true).unwrap();
        loss((&net, &store), &leaf, &[3]).backward().unwrap();
        let cut = gradient_values(&store);

        let function = |parameters: &[f64]| {
            reference_loss(kind, (parameters, &lengths), (&data, Some((3, &base))))
        };
        assert_gradient(
            &cut,
            &numeric_gradient(&function, &point),
            "truncated gradient equals the gradient with the prefix held fixed",
        );

        let separation: f32 = full
            .iter()
            .zip(&cut)
            .map(|(left, right)| (left - right).abs())
            .sum();

        assert!(
            separation > 1e-3,
            "truncated and full gradients differ (L1 gap {separation})"
        );

        let per_step = values(&leaf.grad().unwrap());
        for row in 0..BATCH {
            for step in 0..steps {
                let slice = &per_step[(row * steps + step) * FEATURES..][..FEATURES];
                let zero = slice.iter().all(|&value| value == 0.0);
                assert_eq!(
                    zero,
                    step < 3,
                    "input gradient at step {step} is cut before 3"
                );
            }
        }
    }
}

fn live(runtime: &Runtime) -> usize {
    runtime.memory_stats().requested_live_bytes()
}

#[test]
fn consumed_graphs_are_released_and_a_carried_state_must_be_detached() {
    let runtime = default_runtime().unwrap();
    let (net, store) = net(GRU);
    let sequence = tensor(&[BATCH, 4, FEATURES], 11);
    let mut readings = Vec::new();

    for _ in 0..10 {
        loss((&net, &store), &sequence, &[]).backward().unwrap();
        store.zero_gradients().unwrap();
        readings.push(live(&runtime));
    }

    assert!(
        readings[1..].windows(2).all(|pair| pair[0] == pair[1]),
        "live bytes do not grow with the number of consumed graphs: {readings:?}"
    );

    // Graphs that are kept (not consumed) do accumulate, one per loss.
    let before = live(&runtime);
    let kept: Vec<Tensor> = (0..4)
        .map(|_| {
            let value = loss((&net, &store), &sequence, &[]);
            value.eval().unwrap();
            value
        })
        .collect();
    let held = live(&runtime);
    assert!(held > before, "a kept loss owns its saved activations");

    for value in &kept {
        value.backward().unwrap();
    }
    drop(kept);
    store.zero_gradients().unwrap();
    assert_eq!(
        live(&runtime),
        before,
        "consuming and dropping releases them"
    );

    // A state carried into the next chunk re-enters the consumed graph unless it is detached.
    let first = LstmState::zeros(BATCH, HIDDEN).unwrap();
    let gru = net.gru.as_ref().unwrap();
    let step = |state: &Tensor| {
        gru.forward(&store, (&sequence.select(1, 0).unwrap(), state))
            .unwrap()
    };
    let carried = step(&first.hidden);
    carried.sum().unwrap().backward().unwrap();
    store.zero_gradients().unwrap();
    let second = step(&carried);
    assert!(
        second.sum().unwrap().backward().is_err(),
        "an undetached carried state points at a released graph"
    );
    store.zero_gradients().unwrap();

    let detached = step(&carried.detach());
    detached.sum().unwrap().backward().unwrap();
    assert!(detached.detach().sum().unwrap().backward().is_err());
}

#[test]
fn planted_recurrence_faults_are_detected() {
    let (net, store) = net(GRU);
    let steps = 6;
    let sequence = tensor(&[BATCH, steps, FEATURES], 12);
    let data = wide(&sequence);
    let (point, lengths) = flat(&store);

    let base: Vec<Vec<f64>> = lengths
        .iter()
        .scan(0, |offset, &length| {
            *offset += length;
            Some(point[*offset - length..*offset].to_vec())
        })
        .take(4)
        .collect();

    let truncated_reference =
        |parameters: &[f64]| reference_loss(GRU, (parameters, &lengths), (&data, Some((3, &base))));
    let expected = numeric_gradient(&truncated_reference, &point);
    let run = |cuts: &[usize]| {
        loss((&net, &store), &sequence, cuts).backward().unwrap();
        let gradient = gradient_values(&store);
        store.zero_gradients().unwrap();
        gradient
    };
    let close = |gradient: &[f32]| {
        gradient
            .iter()
            .zip(&expected)
            .all(|(&actual, &want)| (f64::from(actual) - want).abs() <= 2e-4 * (1.0 + want.abs()))
    };

    assert_detected(
        "a truncation that never detaches",
        (close(&run(&[3])), close(&run(&[]))),
    );
    assert_detected(
        "a truncation that detaches one step too late",
        (close(&run(&[3])), close(&run(&[4]))),
    );
    assert_detected(
        "a truncation that detaches at every step",
        (close(&run(&[3])), close(&run(&[1, 2, 3, 4, 5]))),
    );

    // A forward value never depends on the history policy.
    assert_eq!(
        bits(&forward((&net, &store), &sequence, &[3])),
        bits(&forward((&net, &store), &sequence, &[]))
    );
}

#[test]
fn the_delayed_recall_task_hides_its_label_in_step_zero() {
    let (sequences, labels) = signals(&mut Stream::new(5), (64, 8)).unwrap();
    assert_eq!(sequences.shape(), &[64, 8, 2]);
    let data = values(&sequences);
    let classes = labels.to_vec::<i64>().unwrap();

    for (sample, &class) in classes.iter().enumerate() {
        let at = |step: usize, channel: usize| data[(sample * 8 + step) * 2 + channel];
        assert_eq!(at(0, 0), if class == 1 { 1.0 } else { -1.0 });
        assert!(
            (1..8).all(|step| at(step, 0) == 0.0),
            "signal only at step 0"
        );
        assert!(
            (0..8).any(|step| at(step, 1) != 0.0),
            "noise channel is live"
        );
    }

    assert!(classes.contains(&0) && classes.contains(&1));
}

#[test]
fn the_repeating_token_task_repeats_with_the_documented_period() {
    let (inputs, targets) = repeats(&mut Stream::new(9), (32, 5)).unwrap();
    assert_eq!(inputs.shape(), &[32, REPEAT_CONTEXT]);
    let (inputs, targets) = (
        inputs.to_vec::<i64>().unwrap(),
        targets.to_vec::<i64>().unwrap(),
    );

    for sample in 0..32 {
        let row = |data: &[i64], at: usize| data[sample * REPEAT_CONTEXT + at];
        for position in 0..REPEAT_CONTEXT {
            if position + 1 < REPEAT_CONTEXT {
                assert_eq!(row(&targets, position), row(&inputs, position + 1), "shift");
            }
            if position >= REPEAT_PERIOD - 1 {
                assert_eq!(
                    row(&targets, position),
                    row(&inputs, position + 1 - REPEAT_PERIOD),
                    "the next token equals the token one period back"
                );
            }
        }

        assert!(inputs.iter().all(|&token| (0..5_i64).contains(&token)));
    }
}
