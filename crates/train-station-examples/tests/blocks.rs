//! Linear, convolution and the three normalizations against independent f64 references written
//! from the definitions, with central-difference gradient checks.
mod support;

use train_station::{ConvPadding, Tensor};
use train_station_examples::layers::conv::{Conv2d, ConvShape};
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::norm::{
    LayerNorm, RmsNorm, layer_norm_composed, rms_norm_composed,
};
use train_station_examples::store::{Builder, Initializer};

use support::references::layer_norm_reference;
use support::{
    assert_close, assert_gradient, bits, gradient_values, matmul, numeric_gradient, tensor,
    transpose, values, wide,
};

#[test]
fn affine_forward_and_gradients_match_f64_with_batch_prefixes() {
    let mut builder = Builder::new(Initializer::random(1));
    let layer = Linear::new(
        &mut builder,
        "a",
        LinearShape {
            input: 4,
            output: 3,
            bias: true,
        },
    )
    .unwrap();
    let mut store = builder.finish();
    store
        .assign(vec![tensor(&[3, 4], 5), tensor(&[3], 6)])
        .unwrap();

    let input = tensor(&[2, 3, 4], 7);
    let output = layer.forward(&store, &input).unwrap();
    assert_eq!(output.shape(), &[2, 3, 3]);
    let rows = wide(&input);

    let forward = |parameters: &[f64]| -> Vec<f64> {
        let (weight, bias) = parameters.split_at(12);
        let product = matmul(&rows, &transpose(weight, (3, 4)), (6, 4, 3));
        product
            .iter()
            .enumerate()
            .map(|(index, value)| value + bias[index % 3])
            .collect()
    };

    let start: Vec<f64> = wide(&store.parameters()[0])
        .into_iter()
        .chain(wide(&store.parameters()[1]))
        .collect();

    assert_close(&values(&output), &forward(&start), "affine forward");
    output
        .flatten(1, -1)
        .unwrap()
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let reference = numeric_gradient(
        &|point| forward(point).iter().map(|value| value * value).sum(),
        &start,
    );

    let actual: Vec<f32> = store
        .gradients()
        .iter()
        .flatten()
        .flat_map(values)
        .collect();

    assert_gradient(&actual, &reference, "affine gradient");
}

fn conv_reference(input: &[f64], parameters: &[f64]) -> Vec<f64> {
    // input [2,2,5,5], weight [3,2,3,3] then bias [3], zero padding 1, stride 1.
    let (weight, bias) = parameters.split_at(3 * 2 * 3 * 3);
    let mut output = vec![0.0; 2 * 3 * 5 * 5];

    for batch in 0..2 {
        for out in 0..3 {
            for row in 0..5i64 {
                for column in 0..5i64 {
                    let mut sum = bias[out];
                    for channel in 0..2 {
                        for kh in 0..3i64 {
                            for kw in 0..3i64 {
                                let (height, width_index) = (row + kh - 1, column + kw - 1);
                                if (0..5).contains(&height) && (0..5).contains(&width_index) {
                                    sum += input[((batch * 2 + channel) * 5 + height as usize) * 5
                                        + width_index as usize]
                                        * weight[((out * 2 + channel) * 3 + kh as usize) * 3
                                            + kw as usize];
                                }
                            }
                        }
                    }
                    output[((batch * 3 + out) * 5 + row as usize) * 5 + column as usize] = sum;
                }
            }
        }
    }

    output
}

#[test]
fn convolution_matches_f64_in_value_input_and_parameter_gradients_and_any_layout() {
    let mut builder = Builder::new(Initializer::random(2));
    let shape = ConvShape {
        input_channels: 2,
        output_channels: 3,
        kernel: 3,
        padding: ConvPadding::Zeros([1, 1]),
    };
    let layer = Conv2d::new(&mut builder, "c", shape).unwrap();
    let mut store = builder.finish();
    store
        .assign(vec![tensor(&[3, 2, 3, 3], 3), tensor(&[3], 4)])
        .unwrap();

    let input = tensor(&[2, 2, 5, 5], 9)
        .detach()
        .requires_grad(true)
        .unwrap();

    let output = layer.forward(&store, &input).unwrap();
    assert_eq!(output.shape(), &[2, 3, 5, 5]);

    let start: Vec<f64> = wide(&store.parameters()[0])
        .into_iter()
        .chain(wide(&store.parameters()[1]))
        .collect();
    let image = wide(&input);

    assert_close(
        &values(&output),
        &conv_reference(&image, &start),
        "conv forward",
    );

    output.square().unwrap().sum().unwrap().backward().unwrap();
    let loss = |parameters: &[f64]| -> f64 {
        conv_reference(&image, parameters)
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
        &numeric_gradient(&loss, &start),
        "conv parameter gradient",
    );

    let input_loss = |point: &[f64]| -> f64 {
        conv_reference(point, &start)
            .iter()
            .map(|value| value * value)
            .sum()
    };

    assert_gradient(
        &gradient_values(&input),
        &numeric_gradient(&input_loss, &image),
        "conv input gradient",
    );

    // Channels-last storage permuted to logical NCHW is read in place and gives the same bits.
    let channels_last = tensor(&[2, 5, 5, 2], 11);
    let view = channels_last.permute(&[0, 3, 1, 2]).unwrap();
    let copy = view.contiguous().unwrap();

    assert_eq!(
        bits(&layer.forward(&store, &view).unwrap()),
        bits(&layer.forward(&store, &copy).unwrap())
    );
}

#[test]
fn layer_norm_fused_and_composed_match_f64_and_agree_on_gradients() {
    let mut builder = Builder::new(Initializer::random(3));
    let layer = LayerNorm::new(&mut builder, "ln", 5).unwrap();
    let mut store = builder.finish();
    store
        .assign(vec![
            tensor(&[5], 1)
                .add(&Tensor::scalar(1.5f32).unwrap())
                .unwrap(),
            tensor(&[5], 2),
        ])
        .unwrap();

    let input = tensor(&[2, 3, 5], 4).detach().requires_grad(true).unwrap();
    let (gain, shift) = (wide(&store.parameters()[0]), wide(&store.parameters()[1]));

    let fused = layer.forward(&store, &input).unwrap();
    let composed =
        layer_norm_composed(&input, &store.value(layer.gain), &store.value(layer.shift)).unwrap();
    let reference = layer_norm_reference(&wide(&input), (&gain, &shift));
    assert_close(&values(&fused), &reference, "fused layer norm");
    assert_close(&values(&composed), &reference, "composed layer norm");

    fused.square().unwrap().sum().unwrap().backward().unwrap();
    let fused_input_gradient = gradient_values(&input);

    let loss = |point: &[f64]| -> f64 {
        layer_norm_reference(point, (&gain, &shift))
            .iter()
            .map(|value| value * value)
            .sum()
    };

    assert_gradient(
        &fused_input_gradient,
        &numeric_gradient(&loss, &wide(&input)),
        "fused input gradient",
    );

    let fused_gain_gradient = values(&store.gradients()[0].clone().unwrap());
    store.zero_gradients().unwrap();
    input.zero_grad().unwrap();

    composed
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_gradient(
        &gradient_values(&input),
        &wide_of(&fused_input_gradient),
        "composed input gradient",
    );
    assert_gradient(
        &values(&store.gradients()[0].clone().unwrap()),
        &wide_of(&fused_gain_gradient),
        "composed gain gradient",
    );
}

fn wide_of(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

#[test]
fn rms_norm_fused_and_composed_match_f64() {
    let mut builder = Builder::new(Initializer::random(3));
    let layer = RmsNorm::new(&mut builder, "rms", 4).unwrap();
    let mut store = builder.finish();
    store.assign(vec![tensor(&[4], 8)]).unwrap();
    let input = tensor(&[3, 4], 10);
    let gain = wide(&store.parameters()[0]);

    let reference: Vec<f64> = wide(&input)
        .chunks(4)
        .flat_map(|row| {
            let scale = 1.0
                / (row.iter().map(|value| value * value).sum::<f64>() / 4.0
                    + f64::from(f32::EPSILON))
                .sqrt();
            row.iter()
                .enumerate()
                .map(|(i, value)| value * scale * gain[i])
                .collect::<Vec<_>>()
        })
        .collect();

    assert_close(
        &values(&layer.forward(&store, &input).unwrap()),
        &reference,
        "fused rms",
    );

    let composed = rms_norm_composed(&input, &store.value(layer.gain)).unwrap();
    assert_close(&values(&composed), &reference, "composed rms");
}

#[test]
fn affine_without_bias_and_with_frozen_inputs_or_weights_follows_the_definitions() {
    let mut builder = Builder::new(Initializer::random(50));
    let layer = Linear::new(
        &mut builder,
        "plain",
        LinearShape {
            input: 3,
            output: 2,
            bias: false,
        },
    )
    .unwrap();
    let mut store = builder.finish();
    store.assign(vec![tensor(&[2, 3], 51)]).unwrap();
    assert_eq!(store.parameters().len(), 1, "no bias parameter exists");

    let weight = wide(&store.parameters()[0]);
    let x = tensor(&[2, 4, 3], 52);
    let output = layer.forward(&store, &x).unwrap();

    let forward = |inputs: &[f64], weights: &[f64]| -> Vec<f64> {
        matmul(inputs, &transpose(weights, (2, 3)), (8, 3, 2))
    };

    assert_close(
        &values(&output),
        &forward(&wide(&x), &weight),
        "no-bias forward",
    );

    // A frozen input (no history, no requires_grad): the weight gets its gradient, the input none.
    output.square().unwrap().sum().unwrap().backward().unwrap();
    assert!(x.grad().is_none(), "a plain input records no gradient");

    let numeric = numeric_gradient(
        &|weights| {
            forward(&wide(&x), weights)
                .iter()
                .map(|value| value * value)
                .sum()
        },
        &weight,
    );

    assert_gradient(
        &gradient_values(&store.parameters()[0]),
        &numeric,
        "weight gradient with a frozen input",
    );

    // A frozen weight (read through detach): only the input receives a gradient.
    store.zero_gradients().unwrap();
    store.set_frozen(layer.weight, true);
    let live = tensor(&[2, 4, 3], 52).detach().requires_grad(true).unwrap();
    layer
        .forward(&store, &live)
        .unwrap()
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert!(
        store.parameters()[0].grad().is_none(),
        "frozen weight: no gradient"
    );

    let numeric = numeric_gradient(
        &|point| {
            forward(point, &weight)
                .iter()
                .map(|value| value * value)
                .sum()
        },
        &wide(&live),
    );

    assert_gradient(
        &gradient_values(&live),
        &numeric,
        "input gradient with a frozen weight",
    );
}
