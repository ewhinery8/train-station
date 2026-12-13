//! Batch normalization (training statistics, running estimates, inference, constant channels,
//! failed updates) and the constant, singleton and small-variance layer-normalization inputs
//! against independent f64 references written from the definitions.
mod support;

use train_station::Tensor;
use train_station_examples::layers::Mode;
use train_station_examples::layers::norm::{BatchNorm, EPSILON, LayerNorm, layer_norm_composed};
use train_station_examples::store::{Builder, Initializer};

use support::references::layer_norm_reference;
use support::{
    assert_close, assert_gradient, bits, gradient_values, numeric_gradient, tensor, values, wide,
};

fn batch_statistics(input: &[f64], channels: usize) -> (Vec<f64>, Vec<f64>) {
    // Input [batch, channels, 2, 2]: each channel has batch * 4 values.
    let per_channel = input.len() / channels;
    let gather = |channel: usize| -> Vec<f64> {
        input
            .iter()
            .enumerate()
            .filter(|(i, _)| (i / 4) % channels == channel)
            .map(|(_, value)| *value)
            .collect()
    };

    let mut means = Vec::new();
    let mut variances = Vec::new();
    for channel in 0..channels {
        let data = gather(channel);
        let mean = data.iter().sum::<f64>() / per_channel as f64;
        means.push(mean);
        variances.push(
            data.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / per_channel as f64,
        );
    }

    (means, variances)
}

fn batch_norm_reference(input: &[f64], statistics: (&[f64], &[f64])) -> Vec<f64> {
    input
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let channel = (i / 4) % 3;
            (value - statistics.0[channel]) / (statistics.1[channel] + f64::from(EPSILON)).sqrt()
        })
        .collect()
}

#[test]
fn batch_norm_train_inference_and_running_statistics_follow_the_definitions() {
    let mut builder = Builder::new(Initializer::random(4));
    let layer = BatchNorm::new(&mut builder, "bn", 3).unwrap();
    let mut store = builder.finish();
    let first = tensor(&[4, 3, 2, 2], 21)
        .detach()
        .requires_grad(true)
        .unwrap();
    let second = tensor(&[4, 3, 2, 2], 22);
    let output = layer.forward(&mut store, (&first, Mode::Train)).unwrap();
    let (mean, variance) = batch_statistics(&wide(&first), 3);

    assert_close(
        &values(&output),
        &batch_norm_reference(&wide(&first), (&mean, &variance)),
        "train output",
    );

    // Gradient of the training-mode output (batch statistics are part of the graph).
    output.square().unwrap().sum().unwrap().backward().unwrap();
    let loss = |point: &[f64]| -> f64 {
        let (means, variances) = batch_statistics(point, 3);
        batch_norm_reference(point, (&means, &variances))
            .iter()
            .map(|x| x * x)
            .sum()
    };
    assert_gradient(
        &gradient_values(&first),
        &numeric_gradient(&loss, &wide(&first)),
        "train input gradient",
    );

    layer.forward(&mut store, (&second, Mode::Train)).unwrap();

    // Running statistics after two updates: r = 0.9 r + 0.1 batch, variance unbiased n/(n-1), n = 16.
    let (mean2, variance2) = batch_statistics(&wide(&second), 3);
    let expected_mean: Vec<f64> = (0..3)
        .map(|channel| 0.9 * (0.9 * 0.0 + 0.1 * mean[channel]) + 0.1 * mean2[channel])
        .collect();
    let unbiased = |variance_value: f64| variance_value * 16.0 / 15.0;
    let expected_variance: Vec<f64> = (0..3)
        .map(|channel| {
            0.9 * (0.9 * 1.0 + 0.1 * unbiased(variance[channel]))
                + 0.1 * unbiased(variance2[channel])
        })
        .collect();

    assert_close(
        &values(store.buffer(layer.running_mean)),
        &expected_mean,
        "running mean",
    );
    assert_close(
        &values(store.buffer(layer.running_variance)),
        &expected_variance,
        "running variance",
    );

    // Inference uses the running statistics, changes no state and is deterministic.
    let before = (
        bits(store.buffer(layer.running_mean)),
        bits(store.buffer(layer.running_variance)),
    );
    let evaluated = layer
        .forward(&mut store, (&second, Mode::Inference))
        .unwrap();
    assert_close(
        &values(&evaluated),
        &batch_norm_reference(&wide(&second), (&expected_mean, &expected_variance)),
        "inference output",
    );
    assert_eq!(
        before,
        (
            bits(store.buffer(layer.running_mean)),
            bits(store.buffer(layer.running_variance))
        )
    );

    // A single value per channel cannot estimate a variance in training.
    let single = tensor(&[1, 3], 1);
    assert!(layer.forward(&mut store, (&single, Mode::Train)).is_err());
}

fn scaled(shape: &[usize], seed: u64, factor: f32) -> Tensor {
    tensor(shape, seed)
        .mul(&Tensor::scalar(factor).unwrap())
        .unwrap()
}

#[test]
fn layer_norm_constant_singleton_and_small_variance_inputs_are_finite_and_match_f64() {
    let mut builder = Builder::new(Initializer::random(31));
    let layer = LayerNorm::new(&mut builder, "ln", 5).unwrap();
    let mut store = builder.finish();
    store
        .assign(vec![tensor(&[5], 32), tensor(&[5], 33)])
        .unwrap();
    let (gain, shift) = (wide(&store.parameters()[0]), wide(&store.parameters()[1]));

    // Row 0 is constant (variance 0), row 1 has variance about 3e-7, far below epsilon 1e-5,
    // row 2 is ordinary. Zero-centered tiny values keep the F32 mean exact enough to compare.
    let mut rows = vec![2.5f32; 5];
    rows.extend(values(&scaled(&[5], 34, 1e-3)));
    rows.extend(values(&tensor(&[5], 35)));
    let input = Tensor::from_slice(&rows)
        .unwrap()
        .reshape(&[3, 5])
        .unwrap()
        .detach()
        .requires_grad(true)
        .unwrap();

    let fused = layer.forward(&store, &input).unwrap();
    let composed =
        layer_norm_composed(&input, &store.value(layer.gain), &store.value(layer.shift)).unwrap();
    let reference = layer_norm_reference(&wide(&input), (&gain, &shift));
    assert_close(&values(&fused), &reference, "fused");
    assert_close(&values(&composed), &reference, "composed");

    // Zero variance: the output is exactly the shift, not NaN.
    assert_eq!(values(&fused)[..5], values(&store.parameters()[1])[..]);

    // Small variance: epsilon dominates, so the row is x * gain / sqrt(eps) up to the mean.
    let small = &wide(&input)[5..10];
    let mean = small.iter().sum::<f64>() / 5.0;
    let variance = small.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 5.0;
    assert!(variance < 1e-6 && variance > 0.0, "{variance}");

    fused.square().unwrap().sum().unwrap().backward().unwrap();
    let loss = |point: &[f64]| -> f64 {
        layer_norm_reference(point, (&gain, &shift))
            .iter()
            .map(|value| value * value)
            .sum()
    };

    let gradient = gradient_values(&input);
    assert!(gradient.iter().all(|value| value.is_finite()));
    assert_gradient(
        &gradient,
        &numeric_gradient(&loss, &wide(&input)),
        "input gradient through zero and tiny variance",
    );

    // A singleton normalization axis has zero variance by definition: output = shift and no
    // gradient reaches the input (the mean absorbs it).
    let mut builder = Builder::new(Initializer::random(36));
    let single = LayerNorm::new(&mut builder, "one", 1).unwrap();
    let mut store = builder.finish();
    store
        .assign(vec![tensor(&[1], 37), tensor(&[1], 38)])
        .unwrap();
    let column = tensor(&[4, 1], 39).detach().requires_grad(true).unwrap();
    let output = single.forward(&store, &column).unwrap();
    assert_eq!(values(&output), vec![values(&store.parameters()[1])[0]; 4]);
    output.sum().unwrap().backward().unwrap();
    assert_eq!(gradient_values(&column), vec![0.0; 4]);
}

#[test]
fn batch_norm_constant_channels_two_value_estimator_and_failed_updates() {
    let mut builder = Builder::new(Initializer::random(40));
    let layer = BatchNorm::new(&mut builder, "bn", 3).unwrap();
    let mut store = builder.finish();

    // Training variance versus running-statistic estimator with the smallest valid count, two
    // values per channel: the batch is normalized with the biased variance ((a - b) / 2)^2, the
    // running variance takes the unbiased estimate 2 * biased, a factor 2 apart.
    let pair = tensor(&[2, 3], 41);
    let output = layer.forward(&mut store, (&pair, Mode::Train)).unwrap();
    let data = wide(&pair);
    let mut biased = [0.0; 3];
    let mut mean = [0.0; 3];

    for channel in 0..3 {
        let (first, second) = (data[channel], data[3 + channel]);
        mean[channel] = (first + second) / 2.0;
        biased[channel] = ((first - second) / 2.0).powi(2);
    }

    let want: Vec<f64> = (0..6)
        .map(|i| (data[i] - mean[i % 3]) / (biased[i % 3] + f64::from(EPSILON)).sqrt())
        .collect();

    assert_close(
        &values(&output),
        &want,
        "normalized with the biased variance",
    );

    let running_variance: Vec<f64> = (0..3)
        .map(|channel| 0.9 + 0.1 * 2.0 * biased[channel])
        .collect();
    let running_mean: Vec<f64> = (0..3).map(|channel| 0.1 * mean[channel]).collect();
    assert_close(
        &values(store.buffer(layer.running_variance)),
        &running_variance,
        "unbiased running variance",
    );
    assert_close(
        &values(store.buffer(layer.running_mean)),
        &running_mean,
        "running mean",
    );

    // One value per channel is an error, and the failed call leaves the state bit for bit.
    let before = (
        bits(store.buffer(layer.running_mean)),
        bits(store.buffer(layer.running_variance)),
    );

    assert!(
        layer
            .forward(&mut store, (&tensor(&[1, 3], 42), Mode::Train))
            .is_err()
    );
    assert_eq!(
        before,
        (
            bits(store.buffer(layer.running_mean)),
            bits(store.buffer(layer.running_variance))
        )
    );

    // A constant channel (variance 0) and a tiny-variance channel stay finite: the output of the
    // constant channel is the shift, and the gradient matches the f64 definition.
    let mut volume = values(&tensor(&[4, 3, 2, 2], 43));
    let tiny = values(&scaled(&[4, 3, 2, 2], 44, 1e-3));

    for sample in 0..4 {
        for position in 0..4 {
            volume[(sample * 3 + 1) * 4 + position] = 0.75;
            volume[(sample * 3 + 2) * 4 + position] = tiny[(sample * 3 + 2) * 4 + position];
        }
    }

    let input = Tensor::from_slice(&volume)
        .unwrap()
        .reshape(&[4, 3, 2, 2])
        .unwrap()
        .detach()
        .requires_grad(true)
        .unwrap();

    let output = layer.forward(&mut store, (&input, Mode::Train)).unwrap();
    let (means, variances) = batch_statistics(&wide(&input), 3);
    assert_eq!(variances[1], 0.0);

    assert_close(
        &values(&output),
        &batch_norm_reference(&wide(&input), (&means, &variances)),
        "constant and tiny channels",
    );

    output.square().unwrap().sum().unwrap().backward().unwrap();
    let loss = |point: &[f64]| -> f64 {
        let (means, variances) = batch_statistics(point, 3);
        batch_norm_reference(point, (&means, &variances))
            .iter()
            .map(|x| x * x)
            .sum()
    };

    let gradient = gradient_values(&input);
    assert!(gradient.iter().all(|value| value.is_finite()));
    assert_gradient(
        &gradient,
        &numeric_gradient(&loss, &wide(&input)),
        "gradient through zero and tiny variance",
    );
}
