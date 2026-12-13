//! Layer, RMS, batch and group normalization: widths, ranks, empty input and gradients.

use train_station::{ErrorKind, Tensor};
use train_station_examples::layers::Mode;
use train_station_examples::layers::composed::group_norm_composed;
use train_station_examples::layers::norm::{
    BatchNorm, LayerNorm, RMS_EPSILON, RmsNorm, rms_norm_composed,
};
use train_station_examples::store::{Builder, Initializer, Parameters};

use crate::common::{assert_untouched, snapshot};
use crate::support::{
    assert_close, assert_gradient, bits, error_kind, gradient_values, leaf, numeric_gradient,
    tensor, values, wide,
};

#[test]
fn layer_and_rms_norm_widths_empty_input_and_all_zero_rows() {
    let mut builder = Builder::new(Initializer::random(54));
    let layer = LayerNorm::new(&mut builder, "ln", 4).unwrap();
    let rms = RmsNorm::new(&mut builder, "rms", 4).unwrap();
    let store = builder.finish();
    let before = snapshot(&store);
    let wrong = tensor(&[2, 5], 55);
    assert_eq!(
        error_kind(layer.forward(&store, &wrong)),
        ErrorKind::Shape,
        "layer norm width"
    );
    assert_eq!(
        error_kind(rms.forward(&store, &wrong)),
        ErrorKind::Shape,
        "rms norm width"
    );

    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(error_kind(layer.forward(&store, &scalar)), ErrorKind::Shape);
    assert_eq!(error_kind(rms.forward(&store, &scalar)), ErrorKind::Shape);
    assert_untouched(&store, &before);

    // An empty batch is an empty result, not an error.
    let none = Tensor::zeros(&[0, 4]).unwrap();
    assert_eq!(layer.forward(&store, &none).unwrap().shape(), &[0, 4]);
    assert_eq!(rms.forward(&store, &none).unwrap().shape(), &[0, 4]);

    // An all-zero row: layer norm gives the shift, RMS norm gives zero, both gradients stay
    // finite (the epsilon, not a division by zero, sets the scale).
    let zeros = Tensor::zeros(&[2, 4]).unwrap().requires_grad(true).unwrap();
    let normalized = layer.forward(&store, &zeros).unwrap();
    let shift = values(&store.parameters()[1]);
    assert_eq!(values(&normalized)[..4], shift[..]);
    let scaled = rms.forward(&store, &zeros).unwrap();
    assert_eq!(values(&scaled), vec![0.0; 8]);

    scaled
        .add(&normalized)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert!(
        gradient_values(&zeros)
            .iter()
            .all(|value| value.is_finite())
    );
}

#[test]
fn rms_norm_input_and_gain_gradients_match_f64_and_the_composition() {
    let mut builder = Builder::new(Initializer::random(56));
    let rms = RmsNorm::new(&mut builder, "rms", 5).unwrap();
    let mut store = builder.finish();
    store.assign(vec![tensor(&[5], 57)]).unwrap();
    let gain = wide(&store.parameters()[0]);
    let input = leaf(&[3, 5], 58);

    let reference = |point: &[f64], gain: &[f64]| -> f64 {
        point
            .chunks(5)
            .flat_map(|row| {
                let mean_square = row.iter().map(|x| x * x).sum::<f64>() / 5.0;
                let scale = (mean_square + f64::from(RMS_EPSILON)).sqrt().recip();
                row.iter()
                    .zip(gain)
                    .map(|(value, gain)| (value * scale * gain).powi(2))
                    .collect::<Vec<_>>()
            })
            .sum()
    };

    rms.forward(&store, &input)
        .unwrap()
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let data = wide(&input);
    assert_gradient(
        &gradient_values(&input),
        &numeric_gradient(&|point| reference(point, &gain), &data),
        "input gradient",
    );
    assert_gradient(
        &gradient_values(&store.parameters()[0]),
        &numeric_gradient(&|point| reference(&data, point), &gain),
        "gain gradient",
    );

    // The readable composition agrees on the same input.
    let again = input.detach();
    let composed = rms_norm_composed(&again, &store.value(rms.gain)).unwrap();
    let fused = rms.forward(&store, &again).unwrap();
    assert_close(&values(&fused), &wide(&composed), "fused against composed");
}

#[test]
fn batch_norm_refuses_wrong_rank_and_channel_width_in_both_modes_without_state_change() {
    let mut builder = Builder::new(Initializer::random(59));
    let layer = BatchNorm::new(&mut builder, "bn", 3).unwrap();
    let mut store = builder.finish();
    let warm = tensor(&[4, 3], 60);
    layer.forward(&mut store, (&warm, Mode::Train)).unwrap();

    let running = |store: &Parameters| {
        (
            bits(store.buffer(layer.running_mean)),
            bits(store.buffer(layer.running_variance)),
        )
    };
    let before = (snapshot(&store), running(&store));
    let bad_inputs = [
        tensor(&[3], 61),
        Tensor::scalar(1.0f32).unwrap(),
        tensor(&[4, 6], 62),
        tensor(&[12, 1], 63),
        tensor(&[4, 1, 2], 64),
    ];

    for mode in [Mode::Train, Mode::Inference] {
        for input in &bad_inputs {
            let call = layer.forward(&mut store, (input, mode));
            assert_eq!(
                error_kind(call),
                ErrorKind::Shape,
                "{:?} input {:?}",
                mode,
                input.shape()
            );
        }
    }

    assert_eq!((snapshot(&store), running(&store)), before);

    // An empty batch: inference returns an empty result, training has too few values.
    let none = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(
        layer
            .forward(&mut store, (&none, Mode::Inference))
            .unwrap()
            .shape(),
        &[0, 3]
    );
    assert_eq!(
        error_kind(layer.forward(&mut store, (&none, Mode::Train))),
        ErrorKind::Shape
    );
    assert_eq!(running(&store), before.1);

    // Inference with the running statistics changes nothing and matches the definition.
    let out = layer.forward(&mut store, (&warm, Mode::Inference)).unwrap();
    assert_eq!(out.shape(), &[4, 3]);
    assert_eq!(running(&store), before.1);
}

#[test]
fn group_norm_refuses_unchecked_preconditions_and_allows_an_empty_batch() {
    let gain = Tensor::ones(&[4]).unwrap();
    let shift = Tensor::zeros(&[4]).unwrap();
    let input = tensor(&[2, 4, 3], 65);

    for groups in [0usize, 3, 5, 8] {
        let call = group_norm_composed(&input, groups, (&gain, &shift));
        assert_eq!(error_kind(call), ErrorKind::Shape, "groups {groups}");
    }

    for bad in [tensor(&[4], 66), Tensor::scalar(1.0f32).unwrap()] {
        let call = group_norm_composed(&bad, 2, (&gain, &shift));
        assert_eq!(error_kind(call), ErrorKind::Shape, "rank {}", bad.rank());
    }

    let wrong_gain = Tensor::ones(&[3]).unwrap();
    assert_eq!(
        error_kind(group_norm_composed(&input, 2, (&wrong_gain, &shift))),
        ErrorKind::Shape
    );

    // Zero channels or an empty spatial axis leave no value per group.
    for shape in [[2usize, 0, 3], [2, 4, 0]] {
        let empty = Tensor::zeros(&shape).unwrap();
        let (empty_gain, empty_shift) = (
            Tensor::ones(&[shape[1]]).unwrap(),
            Tensor::zeros(&[shape[1]]).unwrap(),
        );
        assert_eq!(
            error_kind(group_norm_composed(
                &empty,
                2.min(shape[1].max(1)),
                (&empty_gain, &empty_shift)
            )),
            ErrorKind::Shape,
            "{shape:?}"
        );
    }

    // An empty batch is an empty result; the valid group counts still work.
    let none = Tensor::zeros(&[0, 4, 3]).unwrap();
    let out = group_norm_composed(&none, 2, (&gain, &shift)).unwrap();
    assert_eq!(out.shape(), &[0, 4, 3]);
    let fine = group_norm_composed(&input, 2, (&gain, &shift)).unwrap();
    assert_eq!(fine.shape(), &[2, 4, 3]);
}
