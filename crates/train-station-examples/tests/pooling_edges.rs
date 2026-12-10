//! Edge and failure-state audit of composition row 3 (pooling): real `-inf` against the `-inf`
//! border, wrong ranks, oversized windows and empty axes, and global pooling.
mod support;

use train_station::{ErrorKind, Tensor};
use train_station_examples::layers::pooling::{
    AverageDivisor, MaxPoolOptions, Window, avg_pool2d, global_max_pool2d, global_mean_pool2d,
    max_pool2d, max_pool2d_padded, max_pool2d_with, pad2d,
};

use support::{
    assert_close, assert_gradient, bits, error_kind, gradient_values, leaf, tensor, values,
};

/// The first real element of output `output` along an axis with stride and `border`.
fn first_real(output: usize, (step, border): (usize, usize)) -> usize {
    (output * step).saturating_sub(border)
}

#[test]
fn real_negative_infinity_routes_to_the_first_real_tap_not_the_border() {
    // A plane of real `-inf` ties with the `-inf` border: PyTorch starts every window's index
    // at its first in-range tap, so the seed lands on a real element, never on the border.
    let plane = Tensor::full(&[1, 1, 3, 3], f32::NEG_INFINITY)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let window = Window { size: 3, step: 1 };
    let pooled = max_pool2d_padded(&plane, (window, 1)).unwrap();
    assert_eq!(pooled.shape(), &[1, 1, 3, 3]);
    assert_eq!(values(&pooled), vec![f32::NEG_INFINITY; 9]);

    pooled.sum().unwrap().backward().unwrap();

    let mut expected = [0.0f32; 9];
    for row in 0..3 {
        for column in 0..3 {
            expected[first_real(row, (1, 1)) * 3 + first_real(column, (1, 1))] += 1.0;
        }
    }

    assert_eq!(expected.iter().sum::<f32>(), 9.0);
    assert_eq!(gradient_values(&plane), expected, "padded helper");

    // The option form agrees, with a dilated window and a ceil-mode tail of `-inf` as well.
    for options in [
        MaxPoolOptions {
            window,
            border: 1,
            dilation: 1,
            ceil_mode: false,
        },
        MaxPoolOptions {
            window: Window { size: 2, step: 1 },
            border: 1,
            dilation: 2,
            ceil_mode: false,
        },
        MaxPoolOptions {
            window: Window { size: 2, step: 2 },
            border: 1,
            dilation: 1,
            ceil_mode: true,
        },
    ] {
        let input = Tensor::full(&[1, 1, 4, 4], f32::NEG_INFINITY)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let pooled = max_pool2d_with(&input, &options).unwrap();
        pooled.sum().unwrap().backward().unwrap();
        let gradient = gradient_values(&input);
        assert_eq!(
            gradient.iter().sum::<f32>(),
            pooled.shape().iter().product::<usize>() as f32,
            "every window delivers its whole seed to a real element: {options:?}"
        );
    }

    // A finite value in the window still wins over the `-inf` border and the `-inf` real taps.
    let mut data = vec![f32::NEG_INFINITY; 9];
    data[4] = -3.0;
    let mixed = Tensor::from_slice(&data)
        .unwrap()
        .reshape(&[1, 1, 3, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    max_pool2d_padded(&mixed, (window, 1))
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut expected = [0.0f32; 9];
    expected[4] = 9.0;

    assert_eq!(gradient_values(&mixed), expected);
}

#[test]
fn pooling_rejects_wrong_ranks_oversized_windows_and_empty_axes_without_panicking() {
    let window = Window { size: 2, step: 1 };
    let rank3 = tensor(&[1, 4, 4], 40);
    let rank5 = tensor(&[1, 1, 1, 4, 4], 41);

    for bad in [&rank3, &rank5] {
        assert_eq!(error_kind(max_pool2d(bad, window)), ErrorKind::Shape);
        assert_eq!(
            error_kind(max_pool2d_padded(bad, (window, 1))),
            ErrorKind::Shape
        );
        assert_eq!(error_kind(pad2d(bad, 1, 0.0)), ErrorKind::Shape);
        assert_eq!(
            error_kind(avg_pool2d(bad, (window, 1), AverageDivisor::ExcludePad)),
            ErrorKind::Shape
        );
    }

    // A window larger than the plane, a zero size and a zero step. The unbordered helpers
    // inherit `unfold`'s refusal (an Index error); the bordered forms check geometry first.
    let plane = tensor(&[1, 1, 3, 3], 42);

    assert_eq!(
        error_kind(max_pool2d(&plane, Window { size: 4, step: 1 })),
        ErrorKind::Index
    );
    assert_eq!(
        error_kind(max_pool2d(&plane, Window { size: 2, step: 0 })),
        ErrorKind::Index
    );
    assert_eq!(
        error_kind(max_pool2d_padded(&plane, (Window { size: 0, step: 1 }, 0))),
        ErrorKind::Shape
    );
    assert_eq!(
        error_kind(max_pool2d_padded(&plane, (Window { size: 4, step: 1 }, 0))),
        ErrorKind::Shape
    );

    // An empty batch pools to an empty batch; an empty plane has no window.
    let empty_batch = max_pool2d(&Tensor::zeros(&[0, 1, 3, 3]).unwrap(), window).unwrap();
    assert_eq!(empty_batch.shape(), &[0, 1, 2, 2]);
    let empty_plane = Tensor::zeros(&[1, 1, 0, 3]).unwrap();
    assert_eq!(
        error_kind(max_pool2d(&empty_plane, window)),
        ErrorKind::Shape
    );
    assert_eq!(
        error_kind(max_pool2d_padded(&empty_plane, (window, 1))),
        ErrorKind::Shape
    );

    // Failures publish no gradient to a tracked input.
    let tracked = leaf(&[1, 1, 3, 3], 43);
    assert_eq!(
        error_kind(max_pool2d(&tracked, Window { size: 4, step: 1 })),
        ErrorKind::Index
    );
    assert!(tracked.grad().is_none());
}

#[test]
fn global_pooling_on_empty_axes_and_a_single_element_plane() {
    let one = leaf(&[2, 3, 1, 1], 44);
    let mean = global_mean_pool2d(&one).unwrap();
    let maxima = global_max_pool2d(&one).unwrap();
    assert_eq!(bits(&mean), bits(&maxima));
    assert_eq!(mean.shape(), &[2, 3]);
    assert_eq!(values(&mean), values(&one.reshape(&[2, 3]).unwrap()));

    maxima.sum().unwrap().backward().unwrap();
    assert_eq!(gradient_values(&one), vec![1.0; 6]);

    // An empty plane or channel axis has nothing to pool (PyTorch refuses it too); an empty
    // batch is legal.
    for empty in [
        Tensor::zeros(&[2, 3, 0, 4]).unwrap(),
        Tensor::zeros(&[2, 0, 3, 4]).unwrap(),
    ] {
        assert_eq!(error_kind(global_mean_pool2d(&empty)), ErrorKind::Shape);
        assert_eq!(error_kind(global_max_pool2d(&empty)), ErrorKind::Shape);
    }

    let no_batch = Tensor::zeros(&[0, 3, 2, 4]).unwrap();
    assert_eq!(global_mean_pool2d(&no_batch).unwrap().shape(), &[0, 3]);
    assert_eq!(global_max_pool2d(&no_batch).unwrap().shape(), &[0, 3]);

    for bad in [tensor(&[3, 4, 4], 45), tensor(&[4, 4], 46)] {
        assert_eq!(error_kind(global_mean_pool2d(&bad)), ErrorKind::Shape);
        assert_eq!(error_kind(global_max_pool2d(&bad)), ErrorKind::Shape);
    }
}

#[test]
fn global_pooling_preserves_signed_plane_seeds_and_first_tied_maxima() {
    let mut data = vec![
        -3.0, -1.0, -1.0, -5.0, -4.0, -2.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, 0.0, 2.0, 2.0, 1.0,
        -3.0, 2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0,
    ];
    let seed_values = [0.5, -1.5, 2.0, -4.0];
    let seed = Tensor::from_slice(&seed_values)
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let input = Tensor::from_slice(&data)
        .unwrap()
        .reshape(&[2, 2, 2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let mean = global_mean_pool2d(&input).unwrap();
    assert_close(
        &values(&mean),
        &[-16.0 / 6.0, -6.0, 4.0 / 6.0, -2.0],
        "global means",
    );

    mean.mul(&seed).unwrap().sum().unwrap().backward().unwrap();

    let spread: Vec<f64> = seed_values
        .iter()
        .flat_map(|&weight| [f64::from(weight) / 6.0; 6])
        .collect();
    assert_gradient(
        &gradient_values(&input),
        &spread,
        "signed global mean seeds",
    );

    data[6..12].fill(f32::NEG_INFINITY);
    let input = Tensor::from_slice(&data)
        .unwrap()
        .reshape(&[2, 2, 2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let maximum = global_max_pool2d(&input).unwrap();
    assert_eq!(values(&maximum), [-1.0, f32::NEG_INFINITY, 2.0, -2.0]);

    maximum
        .mul(&seed)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut expected = [0.0; 24];
    for (index, weight) in [1, 6, 13, 18].into_iter().zip(seed_values) {
        expected[index] = weight;
    }
    assert_eq!(gradient_values(&input), expected);
}

#[test]
fn constant_padding_copies_only_real_taps_and_crops_signed_seed_gradients() {
    let input = leaf(&[2, 2, 2, 3], 47);
    let original = values(&input);
    let output = pad2d(&input, 1, -7.5).unwrap();
    assert_eq!(output.shape(), &[2, 2, 4, 5]);

    let seeds: Vec<f32> = (0..80)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 } * (index + 1) as f32 / 8.0)
        .collect();
    let mut expected_output = vec![-7.5; 80];
    let mut expected_gradient = vec![0.0; 24];

    for plane in 0..4 {
        for row in 0..2 {
            for column in 0..3 {
                let source = plane * 6 + row * 3 + column;
                let destination = plane * 20 + (row + 1) * 5 + column + 1;
                expected_output[destination] = original[source];
                expected_gradient[source] = seeds[destination];
            }
        }
    }

    assert_eq!(values(&output), expected_output);
    let seed = Tensor::from_slice(&seeds)
        .unwrap()
        .reshape(&[2, 2, 4, 5])
        .unwrap();
    output
        .mul(&seed)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(gradient_values(&input), expected_gradient);
    assert_eq!(values(&input), original);
    assert_eq!(bits(&pad2d(&input, 0, -7.5).unwrap()), bits(&input));
}
