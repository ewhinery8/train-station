//! A whole small CNN (convolution, batch norm in train mode, ReLU, max pool, affine, cross
//! entropy) differentiated against an f64 reference, and planted faults: each deliberately wrong
//! variant must fail the same independent check the correct block passes.
mod support;

use train_station::{ConvPadding, GeneratorState, Tensor};
use train_station_examples::layers::Mode;
use train_station_examples::layers::attention::{AttentionMask, MultiheadAttention, causal_mask};
use train_station_examples::layers::conv::{Conv2d, ConvShape};
use train_station_examples::layers::dropout::Dropout;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::norm::{BatchNorm, EPSILON, LayerNorm};
use train_station_examples::layers::pooling::{Window, max_pool2d, pad2d};
use train_station_examples::layers::recurrent::{CellShape, GruCell};
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters};

use support::{
    assert_close, assert_detected, assert_gradient, bits, close_to, matmul, numeric_gradient,
    pseudo, transpose, values, wide,
};

fn tensor(shape: &[usize], seed: u64) -> Tensor {
    Tensor::from_slice(&pseudo(seed, shape.iter().product()))
        .unwrap()
        .reshape(shape)
        .unwrap()
}

const LABELS: [i64; 2] = [1, 2];

struct Net {
    conv: Conv2d,
    norm: BatchNorm,
    head: Linear,
}

fn net() -> (Net, Parameters) {
    let mut builder = Builder::new(Initializer::random(1));
    let shape = ConvShape {
        input_channels: 1,
        output_channels: 2,
        kernel: 3,
        padding: ConvPadding::Valid,
    };
    let conv = Conv2d::new(&mut builder, "conv", shape).unwrap();
    let norm = BatchNorm::new(&mut builder, "norm", 2).unwrap();
    let head = Linear::new(
        &mut builder,
        "head",
        LinearShape {
            input: 8,
            output: 3,
            bias: true,
        },
    )
    .unwrap();

    let mut store = builder.finish();
    let tensors: Vec<Tensor> = store
        .parameters()
        .iter()
        .enumerate()
        .map(|(index, parameter)| tensor(parameter.shape(), 50 + index as u64))
        .chain([
            store.buffer(norm.running_mean).clone(),
            store.buffer(norm.running_variance).clone(),
        ])
        .collect();
    store.assign(tensors).unwrap();

    (Net { conv, norm, head }, store)
}

/// Parameter order: conv.weight 18, conv.bias 2, norm.gain 2, norm.shift 2, head.weight 24, head.bias 3.
fn reference_loss(image: &[f64], flat: &[f64]) -> f64 {
    let (cw, rest) = flat.split_at(18);
    let (cb, rest) = rest.split_at(2);
    let (gain, rest) = rest.split_at(2);
    let (shift, rest) = rest.split_at(2);
    let (hw, hb) = rest.split_at(24);

    // conv: image [2,1,6,6] -> [2,2,4,4]
    let mut conv = vec![0.0; 2 * 2 * 16];
    for n in 0..2 {
        for filter in 0..2 {
            for line in 0..4 {
                for column in 0..4 {
                    let mut sum = cb[filter];
                    for kh in 0..3 {
                        for kw in 0..3 {
                            sum += image[n * 36 + (line + kh) * 6 + column + kw]
                                * cw[filter * 9 + kh * 3 + kw];
                        }
                    }
                    conv[((n * 2 + filter) * 4 + line) * 4 + column] = sum;
                }
            }
        }
    }

    // batch norm per channel over n, h, w (biased variance), then relu
    let mut activated = conv.clone();
    for filter in 0..2 {
        let data: Vec<f64> = (0..2)
            .flat_map(|n| (0..16).map(move |i| (n, i)))
            .map(|(n, i)| conv[(n * 2 + filter) * 16 + i])
            .collect();

        let mean = data.iter().sum::<f64>() / 32.0;
        let variance = data.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / 32.0;

        for n in 0..2 {
            for i in 0..16 {
                let index = (n * 2 + filter) * 16 + i;
                let normalized = (conv[index] - mean) / (variance + f64::from(EPSILON)).sqrt()
                    * gain[filter]
                    + shift[filter];
                activated[index] = normalized.max(0.0);
            }
        }
    }

    // max pool 2x2 -> [2,2,2,2] flattened to 8 per sample
    let mut features = vec![0.0; 16];
    for n in 0..2 {
        for filter in 0..2 {
            for line in 0..2 {
                for column in 0..2 {
                    let best = (0..2)
                        .flat_map(|dh| (0..2).map(move |dw| (dh, dw)))
                        .map(|(dh, dw)| {
                            activated[((n * 2 + filter) * 4 + 2 * line + dh) * 4 + 2 * column + dw]
                        })
                        .fold(f64::NEG_INFINITY, f64::max);

                    features[n * 8 + (filter * 2 + line) * 2 + column] = best;
                }
            }
        }
    }

    let logits = matmul(&features, &transpose(hw, (3, 8)), (2, 8, 3));
    let mut loss = 0.0;
    for n in 0..2 {
        let row: Vec<f64> = (0..3).map(|k| logits[n * 3 + k] + hb[k]).collect();
        let top = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = top
            + row
                .iter()
                .map(|value| (value - top).exp())
                .sum::<f64>()
                .ln();

        loss += (log_sum - row[LABELS[n] as usize]) / 2.0;
    }

    loss
}

#[test]
fn the_whole_cnn_loss_and_every_parameter_gradient_match_f64() {
    let (net, mut store) = net();
    let image = tensor(&[2, 1, 6, 6], 77);
    let hidden = net.conv.forward(&store, &image).unwrap();
    let hidden = net
        .norm
        .forward(&mut store, (&hidden, Mode::Train))
        .unwrap()
        .relu()
        .unwrap();
    let pooled = max_pool2d(&hidden, Window { size: 2, step: 2 })
        .unwrap()
        .reshape(&[2, 8])
        .unwrap();
    let logits = net.head.forward(&store, &pooled).unwrap();
    let loss = logits
        .cross_entropy(&Tensor::from_slice(&LABELS).unwrap())
        .unwrap();

    loss.backward().unwrap();
    let start: Vec<f64> = store.parameters().iter().flat_map(wide).collect();
    let data = wide(&image);
    assert_close(&values(&loss), &[reference_loss(&data, &start)], "loss");

    let actual: Vec<f32> = store
        .gradients()
        .iter()
        .flatten()
        .flat_map(values)
        .collect();
    let reference = numeric_gradient(&|point| reference_loss(&data, point), &start);

    assert_gradient(&actual, &reference, "all 51 parameter gradients");
}

#[test]
fn three_sgd_updates_of_the_cnn_match_an_f64_reference_trajectory() {
    let (net, mut store) = net();
    let image = tensor(&[2, 1, 6, 6], 77);
    let data = wide(&image);
    let mut reference: Vec<f64> = store.parameters().iter().flat_map(wide).collect();

    let mut optimizer = Sgd::new(
        SgdSettings {
            learning_rate: 0.05,
            momentum: 0.0,
            nesterov: false,
        },
        store.parameters(),
    )
    .unwrap();

    for _ in 0..3 {
        let hidden = net.conv.forward(&store, &image).unwrap();
        let hidden = net
            .norm
            .forward(&mut store, (&hidden, Mode::Train))
            .unwrap()
            .relu()
            .unwrap();
        let pooled = max_pool2d(&hidden, Window { size: 2, step: 2 })
            .unwrap()
            .reshape(&[2, 8])
            .unwrap();
        let logits = net.head.forward(&store, &pooled).unwrap();

        logits
            .cross_entropy(&Tensor::from_slice(&LABELS).unwrap())
            .unwrap()
            .backward()
            .unwrap();

        let gradients = store.gradients();
        optimizer.step(store.parameters_mut(), &gradients).unwrap();
        store.zero_gradients().unwrap();

        let gradient = numeric_gradient(&|point| reference_loss(&data, point), &reference);
        for (value, slope) in reference.iter_mut().zip(gradient) {
            *value -= 0.05 * slope;
        }
    }
    let actual: Vec<f32> = store.parameters().iter().flat_map(values).collect();
    assert_close(&actual, &reference, "parameters after three updates");
}

#[test]
fn inverted_attention_mask_polarity_is_detected() {
    let mut builder = Builder::new(Initializer::random(1));
    let block = MultiheadAttention::new(&mut builder, "a", (4, 2)).unwrap();
    let mut store = builder.finish();

    let tensors = store
        .parameters()
        .iter()
        .enumerate()
        .map(|(i, parameter)| tensor(parameter.shape(), 9 + i as u64))
        .collect();
    store.assign(tensors).unwrap();

    let input = tensor(&[1, 3, 4], 3);
    let causal = block
        .forward(&store, (&input, AttentionMask::Causal))
        .unwrap();

    let mask = causal_mask(3).unwrap();
    let same = block
        .forward(&store, (&input, AttentionMask::Explicit(&mask)))
        .unwrap();
    let inverted = mask.logical_not().unwrap();

    // The inverted mask hides the diagonal and the past: row 0 sees nothing, and others differ.
    let flipped = block
        .forward(&store, (&input, AttentionMask::Explicit(&inverted)))
        .unwrap();

    assert_detected(
        "inverted mask polarity",
        (
            close_to(&values(&same), &wide(&causal)),
            close_to(&values(&flipped), &wide(&causal)),
        ),
    );
}

#[test]
fn swapped_gru_gates_are_detected() {
    let mut builder = Builder::new(Initializer::random(2));
    let cell = GruCell::new(
        &mut builder,
        "g",
        CellShape {
            input: 3,
            hidden: 4,
        },
    )
    .unwrap();

    let mut store = builder.finish();
    let tensors = store
        .parameters()
        .iter()
        .enumerate()
        .map(|(i, parameter)| tensor(parameter.shape(), 20 + i as u64))
        .collect();
    store.assign(tensors).unwrap();

    let input = tensor(&[2, 3], 5);
    let state = tensor(&[2, 4], 6);
    let step = cell.forward(&store, (&input, &state)).unwrap();

    // The cell computed step by step with gate order (reset, update, new) from the definition.
    let weights: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();
    let (current, previous) = (wide(&input), wide(&state));

    let gates = |swap: bool| -> Vec<f64> {
        let from_x = matmul(&current, &transpose(&weights[0], (12, 3)), (2, 3, 12));
        let from_h = matmul(&previous, &transpose(&weights[1], (12, 4)), (2, 4, 12));
        let sigmoid = |value: f64| 1.0 / (1.0 + (-value).exp());
        let mut out = vec![0.0; 8];
        for row in 0..2 {
            for unit in 0..4 {
                let pre = |gate: usize, hidden: bool| {
                    if hidden {
                        from_h[row * 12 + gate * 4 + unit] + weights[3][gate * 4 + unit]
                    } else {
                        from_x[row * 12 + gate * 4 + unit] + weights[2][gate * 4 + unit]
                    }
                };
                let (reset_gate, update_gate) = if swap { (1, 0) } else { (0, 1) };
                let reset = sigmoid(pre(reset_gate, false) + pre(reset_gate, true));
                let update = sigmoid(pre(update_gate, false) + pre(update_gate, true));
                let candidate = (pre(2, false) + reset * pre(2, true)).tanh();
                out[row * 4 + unit] =
                    (1.0 - update) * candidate + update * previous[row * 4 + unit];
            }
        }
        out
    };

    assert_detected(
        "swapped reset and update gates",
        (
            close_to(&values(&step), &gates(false)),
            close_to(&values(&step), &gates(true)),
        ),
    );
}

#[test]
fn batch_norm_inference_with_batch_statistics_is_detected() {
    let mut builder = Builder::new(Initializer::random(3));
    let norm = BatchNorm::new(&mut builder, "n", 2).unwrap();
    let mut store = builder.finish();
    let input = tensor(&[4, 2, 2, 2], 13);

    // Running statistics are the defaults (mean 0, variance 1): inference must be the identity
    // scaled by 1/sqrt(1 + eps); batch statistics would re-center the data.
    let inference = norm.forward(&mut store, (&input, Mode::Inference)).unwrap();

    let scale = 1.0 / (1.0 + f64::from(EPSILON)).sqrt();
    let reference: Vec<f64> = wide(&input).iter().map(|value| value * scale).collect();
    let trained = norm.forward(&mut store, (&input, Mode::Train)).unwrap();

    assert_detected(
        "train statistics used at inference",
        (
            close_to(&values(&inference), &reference),
            close_to(&values(&trained), &reference),
        ),
    );
}

#[test]
fn dropout_without_rescaling_and_stale_keys_are_detected() {
    let input = Tensor::ones(&[8, 16]).unwrap();
    let key = GeneratorState::new(3).with_counter(0);

    let (kept, next) = Dropout { rate: 0.5 }
        .forward(&input, (Mode::Train, key))
        .unwrap();

    let scaled = |tensor: &Tensor| {
        values(tensor)
            .iter()
            .all(|&value| value == 0.0 || value == 2.0)
    };

    // Fault: the mask is applied without the 1/(1-p) scale.
    let unscaled = input
        .mul(
            &kept
                .gt(&Tensor::scalar(0.0f32).unwrap())
                .unwrap()
                .cast(&train_station::F32_DTYPE)
                .unwrap(),
        )
        .unwrap();

    assert_detected(
        "missing inverted scaling",
        (scaled(&kept), scaled(&unscaled)),
    );

    // Fault: the application forgets to store the advanced key, so the next mask repeats.
    let (second, _) = Dropout { rate: 0.5 }
        .forward(&input, (Mode::Train, next))
        .unwrap();
    let (stale, _) = Dropout { rate: 0.5 }
        .forward(&input, (Mode::Train, key))
        .unwrap();

    assert_detected(
        "stale key reuse",
        (bits(&second) != bits(&kept), bits(&stale) != bits(&kept)),
    );
}

#[test]
fn zero_padding_before_a_negative_max_pool_is_detected() {
    let negative = Tensor::full(&[1, 1, 2, 2], -3.0).unwrap();
    let window = Window { size: 2, step: 2 };

    let correct = max_pool2d(&pad2d(&negative, 1, f32::NEG_INFINITY).unwrap(), window).unwrap();
    let faulty = max_pool2d(&pad2d(&negative, 1, 0.0).unwrap(), window).unwrap();

    let reference = vec![-3.0f64; 4];

    assert_detected(
        "zero padding for max pool",
        (
            close_to(&values(&correct), &reference),
            close_to(&values(&faulty), &reference),
        ),
    );
}

#[test]
fn layer_norm_with_an_unbiased_variance_is_detected() {
    let mut builder = Builder::new(Initializer::random(4));
    let layer = LayerNorm::new(&mut builder, "ln", 5).unwrap();
    let store = builder.finish();
    let input = tensor(&[3, 5], 31);

    let correct = layer.forward(&store, &input).unwrap();

    let reference: Vec<f64> = wide(&input)
        .chunks(5)
        .flat_map(|row| {
            let mean = row.iter().sum::<f64>() / 5.0;
            let variance = row.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / 5.0;
            row.iter()
                .map(|value| (value - mean) / (variance + f64::from(EPSILON)).sqrt())
                .collect::<Vec<_>>()
        })
        .collect();

    let faulty = input
        .layer_norm_eps(&[5], None, None, 1e-5)
        .unwrap()
        .mul(&Tensor::scalar((4.0f32 / 5.0).sqrt()).unwrap())
        .unwrap();

    assert_detected(
        "wrong variance estimator",
        (
            close_to(&values(&correct), &reference),
            close_to(&values(&faulty), &reference),
        ),
    );
}

#[test]
fn a_frozen_slot_read_without_detach_receives_a_gradient_and_is_detected() {
    let mut builder = Builder::new(Initializer::random(5));
    let layer = Linear::new(
        &mut builder,
        "a",
        LinearShape {
            input: 2,
            output: 2,
            bias: true,
        },
    )
    .unwrap();
    let mut store = builder.finish();

    store.set_frozen(layer.weight, true);
    let input = tensor(&[3, 2], 1);

    layer
        .forward(&store, &input)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let gradients = store.gradients();
    let correct = gradients[0].is_none() && gradients[1].is_some();
    store.zero_gradients().unwrap();

    // Fault: forward reads the leaf directly instead of through `value`.
    input
        .linear(&store.parameters()[0], Some(&store.parameters()[1]))
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_detected(
        "frozen parameter read without detach",
        (correct, store.gradients()[0].is_none()),
    );
}
