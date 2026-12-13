//! Dropout keys and edge rates, recurrent cells over shared steps, and explicit truncation,
//! against independent f64 references.
mod support;

use train_station::runtime::CpuExecutionOptions;
use train_station::{
    BuiltinCpuProvider, ConvOptions, Distribution, GeneratorState, Runtime, Tensor,
};
use train_station_examples::data::Stream;
use train_station_examples::layers::Mode;
use train_station_examples::layers::conv::{Conv2d, ConvSpec};
use train_station_examples::layers::dropout::Dropout;
use train_station_examples::layers::embedding::Embedding;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::recurrent::{
    CellShape, GruCell, LstmCell, LstmState, RnnCell, zero_state,
};
use train_station_examples::store::{Builder, Initializer};

use support::references::unroll_reference;
use support::{assert_close, assert_gradient, bits, filled, leaf, numeric_gradient, values, wide};

#[test]
fn dropout_keys_are_owned_replayed_and_edge_rates_are_exact() {
    let input = Tensor::ones(&[8, 16]).unwrap();
    let key = GeneratorState::new(9).with_counter(0);
    let half = Dropout { rate: 0.5 };

    let (first, next) = half.forward(&input, (Mode::Train, key)).unwrap();
    assert_eq!(next.counter(), 128, "reserves one counter per element");
    let (replay, _) = half.forward(&input, (Mode::Train, key)).unwrap();
    assert_eq!(bits(&first), bits(&replay), "same key, same mask");
    let (fresh, _) = half.forward(&input, (Mode::Train, next)).unwrap();
    assert_ne!(bits(&first), bits(&fresh), "advanced key, new mask");

    let survivors: Vec<f32> = values(&first);
    assert!(
        survivors.iter().all(|&value| value == 0.0 || value == 2.0),
        "kept values are scaled by 1/(1-p)"
    );
    let kept = survivors.iter().filter(|&&value| value > 0.0).count();
    assert!(
        (40..=88).contains(&kept),
        "about half of 128 are kept, got {kept}"
    );

    let (evaluated, same) = half.forward(&input, (Mode::Inference, key)).unwrap();
    assert_eq!(
        (bits(&evaluated), same),
        (bits(&input), key),
        "inference is identity and reserves nothing"
    );

    let (zero, _) = Dropout { rate: 0.0 }
        .forward(&input, (Mode::Train, key))
        .unwrap();
    assert_eq!(bits(&zero), bits(&input));

    let (all, _) = Dropout { rate: 1.0 }
        .forward(&input, (Mode::Train, key))
        .unwrap();
    assert!(
        values(&all).iter().all(|&value| value == 0.0),
        "p = 1 gives zeros, not NaN"
    );
}

#[test]
fn recurrent_cells_match_f64_over_three_shared_steps_and_gradients_sum_over_time() {
    let shape = CellShape {
        input: 3,
        hidden: 4,
    };
    let steps: Vec<Tensor> = (0..3).map(|step| leaf(&[2, 3], 200 + step)).collect();

    for kind in 0..3usize {
        let mut builder = Builder::new(Initializer::random(3));
        let (rnn, gru, lstm);

        match kind {
            0 => {
                rnn = Some(RnnCell::new(&mut builder, "cell", shape).unwrap());
                gru = None;
                lstm = None;
            }
            1 => {
                gru = Some(GruCell::new(&mut builder, "cell", shape).unwrap());
                rnn = None;
                lstm = None;
            }
            _ => {
                lstm = Some(LstmCell::new(&mut builder, "cell", shape).unwrap());
                rnn = None;
                gru = None;
            }
        }

        let mut store = builder.finish();
        filled(&mut store, 300 + kind as u64);
        let mut hidden = zero_state(2, 4).unwrap();
        let mut full = LstmState::zeros(2, 4).unwrap();

        for step in &steps {
            if let Some(cell) = &rnn {
                hidden = cell.forward(&store, (step, &hidden)).unwrap();
            }
            if let Some(cell) = &gru {
                hidden = cell.forward(&store, (step, &hidden)).unwrap();
            }
            if let Some(cell) = &lstm {
                full = cell.forward(&store, (step, &full)).unwrap();
                hidden = full.hidden.clone();
            }
        }

        let parameters: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();
        let inputs: Vec<Vec<f64>> = steps.iter().map(wide).collect();
        assert_close(
            &values(&hidden),
            &unroll_reference(kind, &parameters, &inputs),
            "final hidden state",
        );

        hidden.square().unwrap().sum().unwrap().backward().unwrap();

        // Gradient with respect to the first step's input and to the shared parameters.
        let loss_inputs = |point: &[f64]| -> f64 {
            let mut all = inputs.clone();
            all[0] = point.to_vec();
            unroll_reference(kind, &parameters, &all)
                .iter()
                .map(|value| value * value)
                .sum()
        };

        assert_gradient(
            &values(&steps[0].grad().unwrap()),
            &numeric_gradient(&loss_inputs, &inputs[0]),
            "first-step input gradient",
        );

        let flat: Vec<f64> = parameters.iter().flatten().copied().collect();
        let lengths: Vec<usize> = parameters.iter().map(Vec::len).collect();

        let loss_parameters = |point: &[f64]| -> f64 {
            let mut offset = 0;
            let split: Vec<Vec<f64>> = lengths
                .iter()
                .map(|&n| {
                    offset += n;
                    point[offset - n..offset].to_vec()
                })
                .collect();
            unroll_reference(kind, &split, &inputs)
                .iter()
                .map(|value| value * value)
                .sum()
        };

        let actual: Vec<f32> = store
            .gradients()
            .iter()
            .flatten()
            .flat_map(values)
            .collect();

        assert_gradient(
            &actual,
            &numeric_gradient(&loss_parameters, &flat),
            "shared parameter gradient",
        );

        for step in &steps {
            step.zero_grad().unwrap();
        }
    }
}

#[test]
fn detaching_the_state_truncates_history_exactly_where_the_application_says() {
    let mut builder = Builder::new(Initializer::random(4));
    let cell = GruCell::new(
        &mut builder,
        "cell",
        CellShape {
            input: 3,
            hidden: 4,
        },
    )
    .unwrap();
    let mut store = builder.finish();
    filled(&mut store, 400);

    let (early, late) = (leaf(&[2, 3], 1), leaf(&[2, 3], 2));
    let state = cell
        .forward(&store, (&early, &zero_state(2, 4).unwrap()))
        .unwrap();
    let kept = cell
        .forward(&store, (&late, &state))
        .unwrap()
        .sum()
        .unwrap();
    kept.backward().unwrap();

    assert!(
        early.grad().is_some(),
        "full backpropagation reaches the first step"
    );

    early.zero_grad().unwrap();
    store.zero_gradients().unwrap();

    let cut = cell
        .forward(&store, (&late, &state.detach()))
        .unwrap()
        .sum()
        .unwrap();
    cut.backward().unwrap();

    let reached = early
        .grad()
        .map(|gradient| values(&gradient).iter().any(|&value| value != 0.0));
    assert_ne!(
        reached,
        Some(true),
        "the detached state blocks the first step's gradient"
    );

    assert_eq!(
        LstmState::zeros(1, 2).unwrap().detach().hidden.shape(),
        &[1, 2]
    );
}

fn dropout_scales(draws: &[f32], rate: f32, mode: Mode) -> Vec<f64> {
    draws
        .iter()
        .map(|&draw| {
            if mode == Mode::Inference || rate == 0.0 {
                1.0
            } else if rate == 1.0 || draw < rate {
                0.0
            } else {
                1.0 / (1.0 - f64::from(rate))
            }
        })
        .collect()
}

#[test]
fn dropout_signed_vjp_uses_the_keyed_mask_and_replays_across_worker_limits() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let shape = [17, 19];
        let key = GeneratorState::new(31).with_counter(7);

        // Independent of dropout's output: read the public uniform primitive, then construct
        // the Bernoulli decision and analytic linear-map VJP with scalar arithmetic.
        let draws = values(&Tensor::uniform(&shape, key, Distribution::uniform(0.0, 1.0)).unwrap());
        let data: Vec<f32> = (0..323)
            .map(|index| (index as f32 - 161.0) / 16.0)
            .collect();
        let seeds: Vec<f32> = (0..323)
            .map(|index| (index as f32 % 13.0 - 6.0) / 8.0)
            .collect();

        let mut baseline = Vec::new();
        for workers in [1, 4] {
            runtime
                .reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(workers))
                .unwrap();

            let mut observations = Vec::new();
            for rate in [0.0f32, 0.25, 0.5, 0.75, draws[0], 1.0] {
                for mode in [Mode::Train, Mode::Inference] {
                    let input = Tensor::from_slice(&data)
                        .unwrap()
                        .reshape(&shape)
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();

                    let (output, next) = Dropout { rate }.forward(&input, (mode, key)).unwrap();
                    let active = mode == Mode::Train && rate > 0.0;
                    assert_eq!(
                        next,
                        GeneratorState::new(key.seed())
                            .with_counter(key.counter() + if active { 323 } else { 0 })
                    );

                    let scales = dropout_scales(&draws, rate, mode);
                    let expected: Vec<f64> = data
                        .iter()
                        .zip(&scales)
                        .map(|(&value, &scale)| f64::from(value) * scale)
                        .collect();
                    let expected_gradient: Vec<f64> = seeds
                        .iter()
                        .zip(&scales)
                        .map(|(&seed, &scale)| f64::from(seed) * scale)
                        .collect();

                    assert_close(&values(&output), &expected, "independent keyed mask output");
                    output
                        .mul(&Tensor::from_slice(&seeds).unwrap().reshape(&shape).unwrap())
                        .unwrap()
                        .sum()
                        .unwrap()
                        .backward()
                        .unwrap();

                    let gradient = input.grad().unwrap();
                    assert_close(&values(&gradient), &expected_gradient, "signed mask VJP");

                    if rate == 0.5 && mode == Mode::Train {
                        let wrong_sign: Vec<f32> = expected_gradient
                            .iter()
                            .map(|&value| -value as f32)
                            .collect();
                        assert!(!support::close_to(&wrong_sign, &expected_gradient));
                    }

                    observations.push((bits(&output), bits(&gradient), next));

                    if active && rate < 1.0 {
                        // A missing inverted scale must fail the same analytic expectation.
                        let faulty: Vec<f32> = data
                            .iter()
                            .zip(&draws)
                            .map(|(&value, &draw)| if draw < rate { 0.0 } else { value })
                            .collect();
                        assert!(!support::close_to(&faulty, &expected));
                    }
                }
            }

            if workers == 1 {
                baseline = observations;
            } else {
                assert_eq!(observations, baseline);
            }
        }
    });
}

fn assert_initial_normal(actual: &Tensor, stream: &mut Stream, scale: f64) {
    let standard = values(&stream.normal(actual.shape(), 1.0).unwrap());
    let expected: Vec<f64> = standard
        .iter()
        .map(|&value| f64::from(value) * scale)
        .collect();

    assert_close(
        &values(actual),
        &expected,
        "initializer scale and stream position",
    );
}

#[test]
fn initialization_uses_declared_fans_and_replays_the_shared_stream() {
    let seed = 53;
    for initializer in [Initializer::random(seed), Initializer::Blank] {
        let mut builder = Builder::new(initializer);
        let affine = Linear::new(
            &mut builder,
            "affine",
            LinearShape {
                input: 4,
                output: 9,
                bias: true,
            },
        )
        .unwrap();
        let conv = Conv2d::new(
            &mut builder,
            "conv",
            ConvSpec {
                input_channels: 4,
                output_channels: 6,
                kernel: [2, 3],
                options: (ConvOptions::default()).with_groups(2),
                bias: true,
            },
        )
        .unwrap();
        let recurrent = GruCell::new(
            &mut builder,
            "gru",
            CellShape {
                input: 3,
                hidden: 4,
            },
        )
        .unwrap();
        let embedding = Embedding::new(&mut builder, "tokens", (7, 3)).unwrap();

        let store = builder.finish();
        let mut stream = Stream::new(seed);
        let scales = [0.5, 1.0 / 12.0f64.sqrt(), 0.5, 0.5, 0.1];
        let weights = [
            affine.weight,
            conv.weight,
            recurrent.input_weight,
            recurrent.hidden_weight,
            embedding.table,
        ];

        for (slot, scale) in weights.into_iter().zip(scales) {
            let parameter = store.value(slot);
            if initializer == Initializer::Blank {
                assert!(values(&parameter).iter().all(|&value| value == 0.0));
            } else {
                assert_initial_normal(&parameter.detach(), &mut stream, scale);
            }
        }

        for parameter in store.parameters() {
            if parameter.shape().len() == 1 {
                assert!(
                    values(parameter).iter().all(|&value| value == 0.0),
                    "biases are zero and consume no draws"
                );
            }
        }

        // These unequal input/output fans distinguish the declared fan-in rule from fan-out.
        let standard = values(&Stream::new(seed).normal(&[9, 4], 1.0).unwrap());
        let wrong_fan: Vec<f64> = standard
            .iter()
            .map(|&value| f64::from(value) / 3.0)
            .collect();

        if initializer != Initializer::Blank {
            assert!(!support::close_to(
                &values(&store.value(affine.weight)),
                &wrong_fan
            ));
        }
    }
}
