//! One- and two-dimensional convolution blocks (stride, padding, dilation, groups, depthwise,
//! with and without bias, batched) against a scalar f64 direct-convolution reference written
//! from the cross-correlation definition. Forward values, the input gradient, the weight
//! gradient and the bias gradient are each compared with central differences of that
//! reference at smooth points (the loss is `sum(output^2)`, smooth in every operand).
mod support;

use train_station::{ConvOptions, ConvPadding, ErrorKind};
use train_station_examples::layers::conv::{Conv2d, ConvShape, ConvSpec};
use train_station_examples::store::{Builder, Initializer};

use support::convolution_reference::{Case, Pad, build, cases, convolve, spec, split};
use support::{
    assert_close, assert_detected, assert_gradient, bits, close_to, gradient_values,
    numeric_gradient, tensor, values, wide,
};

#[test]
fn convolution_values_and_every_vjp_match_the_direct_reference_for_all_options() {
    for (index, case) in cases().iter().enumerate() {
        let (store, forward) = build(case, index as u64 + 1);
        let mut input_dims = vec![case.batch, case.channels.0];
        input_dims.extend(&case.spatial);
        let input = tensor(&input_dims, 700 + index as u64)
            .detach()
            .requires_grad(true)
            .unwrap();

        assert_eq!(
            store.parameters()[0].shape(),
            case.weight_dims().as_slice(),
            "{}: weight shape",
            case.name
        );
        assert_eq!(
            store.parameters().len(),
            1 + usize::from(case.bias),
            "{}: bias presence",
            case.name
        );

        let output = forward(&store, &input).unwrap();
        let mut output_dims = vec![case.batch, case.channels.1];
        output_dims.extend(case.output_spatial());
        assert_eq!(
            output.shape(),
            output_dims.as_slice(),
            "{}: shape",
            case.name
        );

        let mut point = wide(&input);
        point.extend(wide(&store.parameters()[0]));
        if case.bias {
            point.extend(wide(&store.parameters()[1]));
        }
        let (xs, ws, bs) = split(&point, case);
        let reference = convolve(case, (xs, ws, bs), false);

        assert_close(
            &values(&output),
            &reference,
            &format!("{}: forward", case.name),
        );

        // A 1x1 kernel is its own flip, so only larger kernels can expose the fault.
        if case.kernel.iter().product::<usize>() > 1 {
            assert_detected(
                &format!("{}: a flipped kernel (true convolution)", case.name),
                (
                    close_to(&values(&output), &reference),
                    close_to(&values(&output), &convolve(case, (xs, ws, bs), true)),
                ),
            );
        }

        output
            .flatten(1, -1)
            .unwrap()
            .square()
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        let loss = |point: &[f64]| -> f64 {
            let (xs, ws, bs) = split(point, case);
            convolve(case, (xs, ws, bs), false)
                .iter()
                .map(|value| value * value)
                .sum()
        };

        let numeric = numeric_gradient(&loss, &point);
        let input_len = xs.len();
        let weight_len = ws.len();

        assert_gradient(
            &gradient_values(&input),
            &numeric[..input_len],
            &format!("{}: input gradient", case.name),
        );
        assert_gradient(
            &gradient_values(&store.parameters()[0]),
            &numeric[input_len..input_len + weight_len],
            &format!("{}: weight gradient", case.name),
        );

        if case.bias {
            assert_gradient(
                &gradient_values(&store.parameters()[1]),
                &numeric[input_len + weight_len..],
                &format!("{}: bias gradient", case.name),
            );
        }
    }
}

#[test]
fn a_frozen_input_gives_parameters_gradients_and_no_input_gradient() {
    let case = &cases()[3];
    let (store, forward) = build(case, 41);
    let input = tensor(&[2, 4, 9], 42);

    forward(&store, &input)
        .unwrap()
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert!(input.grad().is_none());
    assert!(store.gradients().iter().all(Option::is_some));
}

#[test]
fn strided_input_storage_gives_the_same_bits_for_every_option() {
    // Logical NCHW read from channels-last storage, with stride, dilation and groups.
    let case = Case {
        name: "layout",
        batch: 2,
        channels: (4, 6),
        groups: 2,
        spatial: vec![8, 7],
        kernel: vec![3, 3],
        stride: vec![2, 2],
        pad: Pad::Zeros(vec![1, 2]),
        dilation: vec![2, 1],
        bias: true,
    };

    let (store, forward) = build(&case, 51);
    let stored = tensor(&[2, 8, 7, 4], 52);
    let view = stored.permute(&[0, 3, 1, 2]).unwrap();
    let copy = view.contiguous().unwrap();

    assert_eq!(
        bits(&forward(&store, &view).unwrap()),
        bits(&forward(&store, &copy).unwrap())
    );
}

#[test]
fn layer_construction_and_forward_reject_invalid_options() {
    let valid = spec::<2>(&cases()[10]);

    for bad in [
        ConvSpec {
            options: (valid.options).with_groups(3),
            ..valid
        },
        ConvSpec {
            options: (valid.options).with_groups(0),
            ..valid
        },
        ConvSpec {
            kernel: [0, 2],
            ..valid
        },
        ConvSpec {
            output_channels: 5,
            ..valid
        },
    ] {
        let mut builder = Builder::new(Initializer::random(1));
        assert!(Conv2d::new(&mut builder, "c", bad).is_err());
    }

    // `Same` needs stride one: the library rejects it when the layer runs.
    let mut builder = Builder::new(Initializer::random(2));
    let layer = Conv2d::new(
        &mut builder,
        "c",
        ConvSpec {
            options: (valid.options)
                .with_stride([2, 2])
                .with_padding(ConvPadding::Same),
            ..valid
        },
    )
    .unwrap();
    let store = builder.finish();

    let error = layer
        .forward(&store, &tensor(&[1, 4, 6, 6], 3))
        .and_then(|output| output.eval().map(|_| ()))
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);

    // The legacy square description is the stride-one layer with bias.
    let mut builder = Builder::new(Initializer::random(3));
    let legacy = Conv2d::new(
        &mut builder,
        "c",
        ConvShape {
            input_channels: 2,
            output_channels: 3,
            kernel: 3,
            padding: ConvPadding::Valid,
        },
    )
    .unwrap();

    assert!(legacy.bias.is_some());
    assert_eq!(legacy.options, ConvOptions::default());
}
