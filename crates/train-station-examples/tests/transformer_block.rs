//! A tiny transformer built from the shared blocks against an independent f64 reference:
//! logits, loss and every parameter gradient (the tied token table included), three SGD updates,
//! causal masking, dropout key ownership, planted faults, the repeating-token task and a reload
//! into a fresh runtime.
mod support;

use train_station::{Arange, BuiltinCpuProvider, GeneratorState, Runtime, Tensor, no_grad};
use train_station_examples::artifact::{Manifest, load_model, save_model};
use train_station_examples::layers::attention::{AttentionMask, MultiheadAttention};
use train_station_examples::layers::dropout::Dropout;
use train_station_examples::layers::embedding::Embedding;
use train_station_examples::layers::feedforward::ResidualFeedforward;
use train_station_examples::layers::linear::Linear;
use train_station_examples::layers::norm::LayerNorm;
use train_station_examples::layers::{Activation, Mode};
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters};

use support::references::{Shape, attention_reference, layer_norm_reference};
use support::{
    assert_close, assert_detected, assert_gradient, bits, close_to, filled, numeric_gradient,
    scratch, values, wide,
};

const BATCH: usize = 2;
const CONTEXT: usize = 4;
const VOCABULARY: usize = 5;
const WIDTH: usize = 4;
const HEADS: usize = 2;
const HIDDEN: usize = 8;
const FIRST: usize = 2;
const TOKENS: [i64; BATCH * CONTEXT] = [1, 3, 1, 4, 0, 3, 3, 2];
const TARGETS: [i64; BATCH * CONTEXT] = [3, 1, 4, 1, 3, 3, 2, 0];

/// Which parts of the block a planted fault removes.
#[derive(Clone, Copy)]
struct Variant {
    causal: bool,
    positions: bool,
    residual: bool,
}

const CORRECT: Variant = Variant {
    causal: true,
    positions: true,
    residual: true,
};

struct Net {
    tokens: Embedding,
    positions: Embedding,
    attention_norm: LayerNorm,
    attention: MultiheadAttention,
    feedforward: ResidualFeedforward,
    final_norm: LayerNorm,
    output: Linear,
    dropout: Dropout,
}

fn net(init: Initializer) -> (Net, Parameters) {
    let mut builder = Builder::new(init);
    let tokens = Embedding::new(&mut builder, "tokens", (VOCABULARY, WIDTH)).unwrap();

    let net = Net {
        tokens,
        positions: Embedding::new(&mut builder, "positions", (CONTEXT, WIDTH)).unwrap(),
        attention_norm: LayerNorm::new(&mut builder, "attention_norm", WIDTH).unwrap(),
        attention: MultiheadAttention::new(&mut builder, "attention", (WIDTH, HEADS)).unwrap(),
        feedforward: ResidualFeedforward::new(
            &mut builder,
            "feedforward",
            (WIDTH, HIDDEN, Activation::Gelu),
        )
        .unwrap(),
        final_norm: LayerNorm::new(&mut builder, "final_norm", WIDTH).unwrap(),
        output: Linear {
            weight: tokens.table,
            bias: None,
        },
        dropout: Dropout { rate: 0.25 },
    };

    (net, builder.finish())
}

fn filled_net() -> (Net, Parameters) {
    let (net, mut store) = net(Initializer::random(1));
    filled(&mut store, 40);
    (net, store)
}

fn ids(values: &[i64]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(&[BATCH, CONTEXT])
        .unwrap()
}

impl Net {
    fn forward(
        &self,
        (store, variant): (&Parameters, Variant),
        (tokens, mode, key): (&Tensor, Mode, GeneratorState),
    ) -> (Tensor, GeneratorState) {
        let length = tokens.shape()[1];
        let places = Tensor::arange(Arange::new(0i64, length as i64, 1)).unwrap();
        let mut embedded = self.tokens.forward(store, tokens).unwrap();

        if variant.positions {
            embedded = embedded
                .add(&self.positions.forward(store, &places).unwrap())
                .unwrap();
        }

        let normalized = self.attention_norm.forward(store, &embedded).unwrap();
        let mask = if variant.causal {
            AttentionMask::Causal
        } else {
            AttentionMask::Full
        };
        let attended = self.attention.forward(store, (&normalized, mask)).unwrap();
        let (attended, key) = self.dropout.forward(&attended, (mode, key)).unwrap();

        let hidden = if variant.residual {
            embedded.add(&attended).unwrap()
        } else {
            attended
        };
        let hidden = self.feedforward.forward(store, &hidden).unwrap();

        let (last, key) = self
            .dropout
            .forward(
                &self.final_norm.forward(store, &hidden).unwrap(),
                (mode, key),
            )
            .unwrap();

        (self.output.forward(store, &last).unwrap(), key)
    }
}

const KEY: GeneratorState = GeneratorState::new(3).with_counter(0);

fn logits(net: &Net, store: &Parameters, variant: Variant) -> Tensor {
    net.forward((store, variant), (&ids(&TOKENS), Mode::Inference, KEY))
        .0
}

/// Cross entropy over input positions `FIRST..`, as the program scores them.
fn scored_loss(logits: &Tensor, targets: &[i64]) -> Tensor {
    let scored = CONTEXT - FIRST;

    let flat = logits
        .narrow(1, FIRST as i64, scored)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape(&[BATCH * scored, VOCABULARY])
        .unwrap();

    let wanted = ids(targets)
        .narrow(1, FIRST as i64, scored)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape(&[BATCH * scored])
        .unwrap();

    flat.cross_entropy(&wanted).unwrap()
}

fn gelu(value: f64) -> f64 {
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (value + 0.044715 * value.powi(3));
    0.5 * value * (1.0 + inner.tanh())
}

fn linear(input: &[f64], (weight, bias): (&[f64], &[f64]), rows: usize) -> Vec<f64> {
    let (outputs, inputs) = (bias.len(), weight.len() / bias.len());
    (0..rows)
        .flat_map(|row| {
            (0..outputs).map(move |unit| {
                bias[unit]
                    + (0..inputs)
                        .map(|k| input[row * inputs + k] * weight[unit * inputs + k])
                        .sum::<f64>()
            })
        })
        .collect()
}

/// f64 logits `[B * T * V]` from the 20 parameter tensors in store order: tokens (0),
/// positions (1), attention norm (2, 3), attention (4..12), feed-forward norm (12, 13), inner
/// layers (14..18), final norm (18, 19).
fn reference_logits(parameters: &[Vec<f64>], variant: Variant) -> Vec<f64> {
    let rows = BATCH * CONTEXT;
    let (table, places) = (&parameters[0], &parameters[1]);

    let embedded: Vec<f64> = TOKENS
        .iter()
        .enumerate()
        .flat_map(|(row, &token)| {
            (0..WIDTH).map(move |k| {
                let place = if variant.positions {
                    places[(row % CONTEXT) * WIDTH + k]
                } else {
                    0.0
                };
                table[token as usize * WIDTH + k] + place
            })
        })
        .collect();

    let normalized = layer_norm_reference(&embedded, (&parameters[2], &parameters[3]));

    let shape = Shape {
        batch: BATCH,
        queries: CONTEXT,
        keys: CONTEXT,
        width: WIDTH,
        heads: HEADS,
    };

    let causal = variant.causal;
    let attended = attention_reference(
        (&normalized, &normalized),
        (&parameters[4..12], &shape),
        &move |query, key| !causal || key <= query,
    );

    let hidden: Vec<f64> = if variant.residual {
        embedded
            .iter()
            .zip(&attended)
            .map(|(left, right)| left + right)
            .collect()
    } else {
        attended
    };

    let normalized = layer_norm_reference(&hidden, (&parameters[12], &parameters[13]));
    let inner: Vec<f64> = linear(&normalized, (&parameters[14], &parameters[15]), rows)
        .into_iter()
        .map(gelu)
        .collect();
    let update = linear(&inner, (&parameters[16], &parameters[17]), rows);

    let summed: Vec<f64> = hidden
        .iter()
        .zip(&update)
        .map(|(left, right)| left + right)
        .collect();

    let last = layer_norm_reference(&summed, (&parameters[18], &parameters[19]));

    linear(&last, (table, &[0.0; VOCABULARY]), rows)
}

fn reference_loss(parameters: &[Vec<f64>], variant: Variant, targets: &[i64]) -> f64 {
    let logits = reference_logits(parameters, variant);
    let mut total = 0.0;
    let mut count = 0.0;

    for row in 0..BATCH * CONTEXT {
        if row % CONTEXT < FIRST {
            continue;
        }

        let line = &logits[row * VOCABULARY..(row + 1) * VOCABULARY];
        let top = line.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = top
            + line
                .iter()
                .map(|value| (value - top).exp())
                .sum::<f64>()
                .ln();

        total -= line[targets[row] as usize] - log_sum;
        count += 1.0;
    }

    total / count
}

fn split(point: &[f64], lengths: &[usize]) -> Vec<Vec<f64>> {
    let mut offset = 0;
    lengths
        .iter()
        .map(|&length| {
            offset += length;
            point[offset - length..offset].to_vec()
        })
        .collect()
}

fn flat(store: &Parameters) -> (Vec<f64>, Vec<usize>) {
    (
        store.parameters().iter().flat_map(wide).collect(),
        store.parameters().iter().map(Tensor::numel).collect(),
    )
}

#[test]
fn logits_loss_and_all_twenty_parameter_gradients_match_f64() {
    let (net, store) = filled_net();
    assert_eq!(store.parameters().len(), 20);

    let (point, lengths) = flat(&store);
    let out = logits(&net, &store, CORRECT);
    assert_close(
        &values(&out),
        &reference_logits(&split(&point, &lengths), CORRECT),
        "logits",
    );

    let loss = scored_loss(&out, &TARGETS);
    loss.backward().unwrap();

    let function = |point: &[f64]| reference_loss(&split(point, &lengths), CORRECT, &TARGETS);
    assert_close(&values(&loss), &[function(&point)], "scored loss");

    let actual: Vec<f32> = store
        .gradients()
        .iter()
        .flat_map(|gradient| values(gradient.as_ref().expect("every parameter is used")))
        .collect();
    assert_gradient(&actual, &numeric_gradient(&function, &point), "gradients");

    // The tied table is read by the lookup and by the projection: every row, including a token
    // that never occurs in the batch (row 2 is used only as an output class here), is nonzero.
    let table = values(&store.parameters()[0].grad().unwrap());

    assert!(
        table
            .chunks(WIDTH)
            .all(|row| row.iter().any(|&value| value != 0.0))
    );
}

#[test]
fn three_sgd_updates_of_the_transformer_match_an_f64_trajectory() {
    let (net, mut store) = filled_net();
    let (mut reference, lengths) = flat(&store);
    let mut optimizer = Sgd::new(
        SgdSettings {
            learning_rate: 0.2,
            momentum: 0.0,
            nesterov: false,
        },
        store.parameters(),
    )
    .unwrap();

    for _ in 0..3 {
        scored_loss(&logits(&net, &store, CORRECT), &TARGETS)
            .backward()
            .unwrap();
        let gradients = store.gradients();
        optimizer.step(store.parameters_mut(), &gradients).unwrap();
        store.zero_gradients().unwrap();
        let function = |point: &[f64]| reference_loss(&split(point, &lengths), CORRECT, &TARGETS);
        let slope = numeric_gradient(&function, &reference);
        for (value, gradient) in reference.iter_mut().zip(slope) {
            *value -= 0.2 * gradient;
        }
    }

    let actual: Vec<f32> = store.parameters().iter().flat_map(values).collect();
    assert_close(&actual, &reference, "parameters after three updates");
}

#[test]
fn the_causal_mask_blocks_the_future_and_removed_parts_are_detected() {
    let (net, store) = filled_net();
    let (point, lengths) = flat(&store);
    let parameters = split(&point, &lengths);
    let base = logits(&net, &store, CORRECT);

    // Changing the token at position 2 of sample 0 leaves positions 0 and 1 bit-identical.
    let mut changed = TOKENS;
    changed[2] = 4;
    let (after, _) = net.forward((&store, CORRECT), (&ids(&changed), Mode::Inference, KEY));
    let (old, new) = (bits(&base), bits(&after));

    let same_position = |position: usize| {
        let start = position * VOCABULARY;
        old[start..start + VOCABULARY] == new[start..start + VOCABULARY]
    };

    assert!(
        same_position(0) && same_position(1),
        "the past cannot see the future"
    );
    assert!(!same_position(2), "the changed position itself moves");

    let check = |variant: Variant| {
        close_to(
            &values(&logits(&net, &store, variant)),
            &reference_logits(&parameters, CORRECT),
        )
    };

    assert_detected(
        "attention without the causal mask",
        (
            check(CORRECT),
            check(Variant {
                causal: false,
                ..CORRECT
            }),
        ),
    );
    assert_detected(
        "missing positional embedding",
        (
            check(CORRECT),
            check(Variant {
                positions: false,
                ..CORRECT
            }),
        ),
    );
    assert_detected(
        "missing residual connection",
        (
            check(CORRECT),
            check(Variant {
                residual: false,
                ..CORRECT
            }),
        ),
    );
}

#[test]
fn dropout_follows_the_key_the_application_passes() {
    let (net, store) = filled_net();
    let tokens = ids(&TOKENS);
    let run = |mode, key| net.forward((&store, CORRECT), (&tokens, mode, key));

    let (first, next) = run(Mode::Train, KEY);
    let (replay, _) = run(Mode::Train, KEY);
    let (fresh, _) = run(Mode::Train, next);
    let (plain, same) = run(Mode::Inference, KEY);

    assert_eq!(bits(&first), bits(&replay), "same key, same masks");
    assert_ne!(
        bits(&first),
        bits(&fresh),
        "the advanced key draws new masks"
    );
    assert_ne!(
        bits(&first),
        bits(&plain),
        "training dropout changes the logits"
    );
    assert_eq!(next.counter(), (2 * BATCH * CONTEXT * WIDTH) as u64);
    assert_eq!(same, KEY, "inference reserves nothing");
    assert_eq!(
        bits(&plain),
        bits(&logits(&net, &store, CORRECT)),
        "inference is deterministic"
    );
}

#[test]
fn a_saved_transformer_reloads_bit_exactly_into_a_fresh_runtime() {
    let (net, store) = filled_net();
    let reference = logits(&net, &store, CORRECT);

    let directory = scratch("transformer");
    let path = directory.join("transformer.tsb");
    let manifest = Manifest::new("transformer_block").with("model.width", WIDTH);

    save_model(
        &path,
        &manifest,
        (&store, &[("reference.logits", &reference)]),
    )
    .unwrap();

    let expected = bits(&reference);
    let fresh = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    fresh.enter(|| {
        let (net, mut blank) = net_blank();
        let shape = [BATCH, CONTEXT, VOCABULARY];

        let loaded = load_model(
            &path,
            &manifest,
            (&mut blank, &[("reference.logits", &shape)]),
        )
        .unwrap();

        let _guard = no_grad();
        let again = logits(&net, &blank, CORRECT);
        assert_eq!(bits(&again), expected);
        assert_eq!(bits(&loaded[0]), expected);
    });

    let wrong = Manifest::new("transformer_block").with("model.width", WIDTH + 1);
    let (_, mut other) = net_blank();

    assert!(
        load_model(
            &path,
            &wrong,
            (
                &mut other,
                &[("reference.logits", &[BATCH, CONTEXT, VOCABULARY])]
            )
        )
        .is_err()
    );
}

fn net_blank() -> (Net, Parameters) {
    net(Initializer::Blank)
}
