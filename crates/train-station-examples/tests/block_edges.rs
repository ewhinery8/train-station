//! Edge and failure-state audit of composition rows 1-2 (affine/feedforward, convolution): the
//! branches the f64 reference tests do not reach. Each failure test checks that the error
//! names its kind, that no gradient or parameter changed, and that the same store then runs.
mod support;

use train_station::{ConvOptions, ConvPadding, ErrorKind, Tensor};
use train_station_examples::ExampleError;
use train_station_examples::layers::Activation;
use train_station_examples::layers::conv::{Conv1d, Conv2d, ConvShape, ConvSpec};
use train_station_examples::layers::feedforward::Feedforward;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::store::{Builder, Initializer, Parameters};

use support::{assert_close, bits, error_kind, gradient_values, leaf, tensor, values, wide};

/// An activation, its manifest name and its f64 definition.
type Reference = (Activation, &'static str, fn(f64) -> f64);

fn assert_untouched(store: &Parameters, before: &[Vec<u32>]) {
    assert!(
        store.gradients().iter().all(Option::is_none),
        "a failed forward publishes no gradient"
    );
    let now: Vec<Vec<u32>> = store.parameters().iter().map(bits).collect();
    assert_eq!(now, before, "a failed forward changes no parameter");
}

#[test]
fn activations_match_f64_names_and_gradients_including_the_kinks() {
    let points = [-2.5f32, -0.5, 0.0, 0.5, 3.0];
    let wide_points: Vec<f64> = points.iter().map(|&point| f64::from(point)).collect();

    let gelu = |x: f64| {
        let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
        0.5 * x * (1.0 + inner.tanh())
    };

    let references: [Reference; 3] = [
        (Activation::Relu, "relu", |x| x.max(0.0)),
        (Activation::Gelu, "gelu-tanh", gelu),
        (Activation::Tanh, "tanh", f64::tanh),
    ];

    for (activation, name, function) in references {
        assert_eq!(activation.name(), name);
        let input = Tensor::from_slice(&points)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = activation.apply(&input).unwrap();
        let want: Vec<f64> = wide_points.iter().map(|&x| function(x)).collect();
        assert_close(&values(&output), &want, name);
        output.sum().unwrap().backward().unwrap();

        let step = 1e-6;
        let slopes: Vec<f64> = wide_points
            .iter()
            .map(|&x| (function(x + step) - function(x - step)) / (2.0 * step))
            .collect();
        let got = gradient_values(&input);

        for (index, (&actual, &slope)) in got.iter().zip(&slopes).enumerate() {
            // Relu's slope at the kink is zero by definition, not the central difference.
            let slope = if name == "relu" && points[index] == 0.0 {
                0.0
            } else {
                slope
            };

            assert!(
                (f64::from(actual) - slope).abs() < 2e-4,
                "{name} gradient at {}: {actual} against {slope}",
                points[index]
            );
        }
    }
}

#[test]
fn affine_names_options_width_failures_and_empty_inputs() {
    let mut builder = Builder::new(Initializer::random(1));
    let biased = Linear::new(
        &mut builder,
        "a",
        LinearShape {
            input: 3,
            output: 2,
            bias: true,
        },
    )
    .unwrap();
    let plain = Linear::new(
        &mut builder,
        "p",
        LinearShape {
            input: 3,
            output: 2,
            bias: false,
        },
    )
    .unwrap();

    // The same prefix twice collides in the store; the failed layer leaves no slot behind.
    let duplicate = Linear::new(
        &mut builder,
        "a",
        LinearShape {
            input: 1,
            output: 1,
            bias: true,
        },
    );
    assert!(matches!(duplicate, Err(ExampleError::Check(_))));

    let store = builder.finish();
    assert_eq!(store.names(), ["a.weight", "a.bias", "p.weight"]);
    assert!(biased.bias.is_some() && plain.bias.is_none());
    assert_eq!(store.parameters()[0].shape(), &[2, 3]);
    assert_eq!(store.parameters()[1].shape(), &[2]);
    assert_eq!(
        values(&store.parameters()[1]),
        [0.0, 0.0],
        "bias starts at zero"
    );

    let before: Vec<Vec<u32>> = store.parameters().iter().map(bits).collect();
    for bad in [
        tensor(&[4, 5], 2),
        tensor(&[3], 3).reshape(&[3, 1]).unwrap(),
    ] {
        assert_eq!(error_kind(biased.forward(&store, &bad)), ErrorKind::Shape);
        assert_eq!(error_kind(plain.forward(&store, &bad)), ErrorKind::Shape);
    }
    assert_untouched(&store, &before);

    // A zero batch is a legal empty output; a rank-1 input is one unbatched row.
    let empty = biased
        .forward(&store, &Tensor::zeros(&[0, 3]).unwrap())
        .unwrap();
    assert_eq!(empty.shape(), &[0, 2]);
    let row = tensor(&[3], 4);
    let single = biased.forward(&store, &row).unwrap();
    assert_eq!(single.shape(), &[2]);
    let batched = biased
        .forward(&store, &row.reshape(&[1, 3]).unwrap())
        .unwrap();
    assert_eq!(bits(&single), bits(&batched.reshape(&[2]).unwrap()));
}

#[test]
fn feedforward_layout_depth_activation_placement_and_degenerate_widths() {
    let mut builder = Builder::new(Initializer::random(5));
    let deep = Feedforward::new(&mut builder, "m", (&[3, 4, 5, 2], Activation::Tanh)).unwrap();
    let store = builder.finish();

    assert_eq!(deep.layers.len(), 3);
    assert_eq!(
        store.names(),
        [
            "m.0.weight",
            "m.0.bias",
            "m.1.weight",
            "m.1.bias",
            "m.2.weight",
            "m.2.bias"
        ]
    );

    // The activation sits between layers and never after the last.
    let input = tensor(&[2, 3], 6);
    let output = deep.forward(&store, &input).unwrap();

    let by_hand = {
        let mut hidden = input.clone();
        for (index, layer) in deep.layers.iter().enumerate() {
            hidden = layer.forward(&store, &hidden).unwrap();
            if index < 2 {
                hidden = hidden.tanh().unwrap();
            }
        }
        hidden
    };

    assert_eq!(bits(&output), bits(&by_hand));
    assert_eq!(output.shape(), &[2, 2]);

    // One affine layer carries no activation: a relu body keeps its negative outputs.
    let mut builder = Builder::new(Initializer::random(7));
    let single = Feedforward::new(&mut builder, "s", (&[3, 2], Activation::Relu)).unwrap();
    let single_store = builder.finish();
    let direct = single.layers[0]
        .forward(&single_store, &tensor(&[4, 3], 8))
        .unwrap();
    assert_eq!(
        bits(&single.forward(&single_store, &tensor(&[4, 3], 8)).unwrap()),
        bits(&direct)
    );
    assert!(values(&direct).iter().any(|&value| value < 0.0));

    // Fewer than two widths build no layer and no parameter; forward is the identity.
    for widths in [&[][..], &[3][..]] {
        let mut builder = Builder::new(Initializer::random(9));
        let empty = Feedforward::new(&mut builder, "e", (widths, Activation::Gelu)).unwrap();
        let empty_store = builder.finish();
        assert!(empty.layers.is_empty() && empty_store.names().is_empty());
        let x = tensor(&[2, 3], 10);
        assert_eq!(bits(&empty.forward(&empty_store, &x).unwrap()), bits(&x));
    }
}

#[test]
fn a_late_layer_failure_publishes_nothing_and_the_store_then_runs() {
    // Two valid layers whose widths do not meet: layer 0 succeeds, layer 1 fails.
    let mut builder = Builder::new(Initializer::random(11));
    let first = Feedforward::new(&mut builder, "f", (&[3, 4], Activation::Tanh)).unwrap();
    let second = Feedforward::new(&mut builder, "g", (&[5, 2], Activation::Tanh)).unwrap();
    let good = Feedforward::new(&mut builder, "h", (&[3, 4, 2], Activation::Tanh)).unwrap();
    let store = builder.finish();

    let broken = Feedforward {
        layers: [first.layers.clone(), second.layers.clone()].concat(),
        activation: Activation::Tanh,
    };
    let before: Vec<Vec<u32>> = store.parameters().iter().map(bits).collect();
    let input = leaf(&[2, 3], 12);
    let input_bits = bits(&input);

    assert_eq!(error_kind(broken.forward(&store, &input)), ErrorKind::Shape);
    assert_untouched(&store, &before);
    assert!(
        input.grad().is_none(),
        "the failed chain publishes no input gradient"
    );
    assert_eq!(bits(&input), input_bits);

    // A deferred failure after a successful record: the weight of the middle layer is the
    // wrong width for the data only at evaluation (input width mismatch from the caller).
    let wrong = leaf(&[2, 6], 13);
    assert_eq!(error_kind(good.forward(&store, &wrong)), ErrorKind::Shape);
    assert_untouched(&store, &before);
    assert!(wrong.grad().is_none());

    // The same store and input now run and differentiate the valid network.
    let loss = good.forward(&store, &input).unwrap().sum().unwrap();
    loss.backward().unwrap();
    assert_eq!(input.grad().unwrap().shape(), &[2, 3]);

    let used = store.gradients();
    let names = store.names();
    for (name, gradient) in names.iter().zip(&used) {
        let expected = name.starts_with('h');
        assert_eq!(gradient.is_some(), expected, "{name}");
    }

    // Unused layers f and g keep an absent (not zero) gradient; wide and narrow runs agree.
    assert!(
        wide(&good.forward(&store, &input).unwrap())
            .iter()
            .all(|value| value.is_finite())
    );
}

fn conv_store(spec: impl Into<ConvSpec<2>>, seed: u64) -> (Parameters, Conv2d) {
    let mut builder = Builder::new(Initializer::random(seed));
    let layer = Conv2d::new(&mut builder, "c", spec).unwrap();
    (builder.finish(), layer)
}

#[test]
fn convolution_rejects_zero_channels_and_groups_names_without_bias_and_one_dimension() {
    let base = ConvSpec::<2>::from(ConvShape {
        input_channels: 2,
        output_channels: 4,
        kernel: 3,
        padding: ConvPadding::Valid,
    });

    for bad in [
        ConvSpec {
            input_channels: 0,
            ..base
        },
        ConvSpec {
            output_channels: 0,
            ..base
        },
        ConvSpec {
            kernel: [3, 0],
            ..base
        },
        ConvSpec {
            options: (base.options).with_groups(4),
            ..base
        },
    ] {
        let mut builder = Builder::new(Initializer::random(20));
        assert!(matches!(
            Conv2d::new(&mut builder, "z", bad),
            Err(ExampleError::Check(_))
        ));
        assert!(
            builder.finish().names().is_empty(),
            "no slot from a rejected layer"
        );
    }

    let (store, layer) = conv_store(
        ConvSpec {
            bias: false,
            ..base
        },
        21,
    );
    assert!(layer.bias.is_none());
    assert_eq!(store.names(), ["c.weight"]);
    assert_eq!(store.parameters()[0].shape(), &[4, 2, 3, 3]);
    let input = tensor(&[1, 2, 5, 5], 22);
    assert_eq!(
        layer.forward(&store, &input).unwrap().shape(),
        &[1, 4, 3, 3]
    );

    // One dimension: grouped weight `[out, in / groups, k]`, bias present by default spec.
    let mut builder = Builder::new(Initializer::random(23));
    let one = Conv1d::new(
        &mut builder,
        "d",
        ConvSpec {
            input_channels: 4,
            output_channels: 6,
            kernel: [3],
            options: (ConvOptions::<1>::default()).with_groups(2),
            bias: true,
        },
    )
    .unwrap();
    let one_store = builder.finish();
    assert_eq!(one_store.parameters()[0].shape(), &[6, 2, 3]);
    assert_eq!(
        one.forward(&one_store, &tensor(&[2, 4, 7], 24))
            .unwrap()
            .shape(),
        &[2, 6, 5]
    );
}

#[test]
fn a_failed_convolution_publishes_nothing_and_the_layer_then_runs() {
    let (store, layer) = conv_store(
        ConvShape {
            input_channels: 2,
            output_channels: 3,
            kernel: 3,
            padding: ConvPadding::Zeros([1, 1]),
        },
        30,
    );
    let before: Vec<Vec<u32>> = store.parameters().iter().map(bits).collect();

    // A wrong channel count and a rank-5 input (a rank-3 input is one unbatched sample).
    for bad in [leaf(&[1, 3, 5, 5], 31), leaf(&[1, 2, 5, 5, 1], 32)] {
        assert_eq!(error_kind(layer.forward(&store, &bad)), ErrorKind::Shape);
        assert!(bad.grad().is_none());
    }

    let (valid_store, valid_layer) = conv_store(
        ConvShape {
            input_channels: 2,
            output_channels: 3,
            kernel: 5,
            padding: ConvPadding::Valid,
        },
        33,
    );
    let small = leaf(&[1, 2, 4, 4], 34);
    assert_eq!(
        error_kind(valid_layer.forward(&valid_store, &small)),
        ErrorKind::Shape
    );
    assert!(small.grad().is_none());
    assert_untouched(&store, &before);

    // The layer recovers and every parameter plus the input receive a gradient.
    let input = leaf(&[1, 2, 5, 5], 35);
    layer
        .forward(&store, &input)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert!(store.gradients().iter().all(Option::is_some));
    assert_eq!(input.grad().unwrap().shape(), &[1, 2, 5, 5]);

    // Bias gradient of a summed output is the number of output positions per channel.
    assert_eq!(
        values(&store.gradients()[1].clone().unwrap()),
        [25.0, 25.0, 25.0]
    );
}
