//! Window pooling (overlap gradients, ties, floor sizing, negative padding) against independent
//! f64 references.
mod support;

use train_station::Tensor;
use train_station_examples::layers::pooling::{
    AverageDivisor, Window, avg_pool2d, global_max_pool2d, global_mean_pool2d, max_pool2d,
    max_pool2d_padded, mean_pool2d, pad2d,
};

use support::{
    assert_close, assert_detected, assert_gradient, bits, close_to, gradient_values,
    numeric_gradient, tensor, values, wide,
};

#[test]
fn pooling_matches_f64_overlap_gradients_ties_floor_sizing_and_negative_padding() {
    let input = tensor(&[1, 2, 5, 5], 31)
        .detach()
        .requires_grad(true)
        .unwrap();
    let window = Window { size: 3, step: 1 };
    let maxima = max_pool2d(&input, window).unwrap();
    assert_eq!(maxima.shape(), &[1, 2, 3, 3]);
    let data = wide(&input);

    let reference: Vec<f64> = (0..2)
        .flat_map(|channel| {
            (0..3).flat_map(move |line| (0..3).map(move |column| (channel, line, column)))
        })
        .map(|(channel, line, column)| {
            (0..3)
                .flat_map(|dh| (0..3).map(move |dw| (dh, dw)))
                .map(|(dh, dw)| data[(channel * 5 + line + dh) * 5 + column + dw])
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    assert_close(&values(&maxima), &reference, "overlapping max pool");

    // Mean pooling: each element's gradient is (windows covering it) / 9 for a sum loss.
    let means = mean_pool2d(&input, window).unwrap();
    means.sum().unwrap().backward().unwrap();
    let coverage = |position: usize| -> f64 {
        (0..3)
            .filter(|&offset| position >= offset && position - offset < 3)
            .count() as f64
    };
    let expected: Vec<f64> = (0..2)
        .flat_map(|_| (0..25).map(|i| coverage(i / 5) * coverage(i % 5) / 9.0))
        .collect();
    assert_gradient(
        &gradient_values(&input),
        &expected,
        "overlap coverage gradient",
    );

    // Floor sizing drops a trailing partial window: length 5, size 2, step 2 -> 2 windows.
    let floor = max_pool2d(&input, Window { size: 2, step: 2 }).unwrap();
    assert_eq!(floor.shape(), &[1, 2, 2, 2]);

    // Ties keep the first element: a constant window routes the whole gradient to element 0.
    let flat = Tensor::ones(&[1, 1, 2, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    max_pool2d(&flat, Window { size: 2, step: 2 })
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(gradient_values(&flat), vec![1.0, 0.0, 0.0, 0.0]);

    // Padding with -inf never wins over negative values; zero padding would.
    let negative = Tensor::full(&[1, 1, 2, 2], -3.0).unwrap();
    let padded = pad2d(&negative, 1, f32::NEG_INFINITY).unwrap();
    assert_eq!(padded.shape(), &[1, 1, 4, 4]);
    let pooled = max_pool2d(&padded, Window { size: 2, step: 2 }).unwrap();
    assert_eq!(values(&pooled), vec![-3.0; 4]);
    let zero_padded = max_pool2d(
        &pad2d(&negative, 1, 0.0).unwrap(),
        Window { size: 2, step: 2 },
    )
    .unwrap();
    assert_eq!(values(&zero_padded), vec![0.0; 4]);
}

#[derive(Clone, Copy)]
enum Pool {
    Max,
    Average(AverageDivisor),
}

/// Input `[n, c, h, w]` pooled with `(size, step, border)`: the outputs and, for every output,
/// the input index each window element reads (`None` in the border), computed in f64 from the
/// window definition. `Max` ignores border elements; ties keep the first row-major element.
struct Pooled {
    values: Vec<f64>,
    /// Per output: the input indices of the real elements of its window, row-major.
    members: Vec<Vec<usize>>,
    /// Per output: the index of the first maximum (empty for averages).
    first_max: Vec<usize>,
}

type Dims = (usize, usize, usize, usize);
type Geometry = (usize, usize, usize);

fn pool_reference(input: &[f64], (dims, geometry): (Dims, Geometry), pool: Pool) -> Pooled {
    let (batch, channels, height, width) = dims;
    let (size, step, border) = geometry;
    let (oh, ow) = (
        (height + 2 * border - size) / step + 1,
        (width + 2 * border - size) / step + 1,
    );
    let mut pooled = Pooled {
        values: Vec::new(),
        members: Vec::new(),
        first_max: Vec::new(),
    };

    for plane in 0..batch * channels {
        for row in 0..oh {
            for column in 0..ow {
                let mut members = Vec::new();
                for dh in 0..size {
                    for dw in 0..size {
                        let row_at = (row * step + dh) as i64 - border as i64;
                        let column_at = (column * step + dw) as i64 - border as i64;
                        if (0..height as i64).contains(&row_at)
                            && (0..width as i64).contains(&column_at)
                        {
                            members.push(
                                plane * height * width
                                    + row_at as usize * width
                                    + column_at as usize,
                            );
                        }
                    }
                }

                match pool {
                    Pool::Max => {
                        let mut best = members[0];
                        for &index in &members {
                            if input[index] > input[best] {
                                best = index;
                            }
                        }
                        pooled.values.push(input[best]);
                        pooled.first_max.push(best);
                    }
                    Pool::Average(divisor) => {
                        let sum: f64 = members.iter().map(|&index| input[index]).sum();
                        let count = match divisor {
                            AverageDivisor::IncludePad => size * size,
                            AverageDivisor::ExcludePad => members.len(),
                        };
                        pooled.values.push(sum / count as f64);
                    }
                }
                pooled.members.push(members);
            }
        }
    }

    pooled
}

fn pooled_tensor(input: &Tensor, geometry: (usize, usize, usize), pool: Pool) -> Tensor {
    let window = Window {
        size: geometry.0,
        step: geometry.1,
    };

    match pool {
        Pool::Max => max_pool2d_padded(input, (window, geometry.2)).unwrap(),
        Pool::Average(divisor) => avg_pool2d(input, (window, geometry.2), divisor).unwrap(),
    }
}

#[test]
fn padded_max_and_average_pooling_match_f64_values_and_gradients_for_both_divisors() {
    // (size, step, border, height, width): overlap, floor sizing, the largest allowed border.
    for (index, &(size, step, border, height, width)) in [
        (3usize, 1usize, 1usize, 5usize, 5usize),
        (3, 2, 1, 6, 7),
        (2, 2, 1, 5, 5),
        (2, 2, 0, 5, 5),
        (3, 2, 0, 7, 6),
    ]
    .iter()
    .enumerate()
    {
        let geometry = (size, step, border);
        let dims = (2, 2, height, width);
        let (oh, ow) = (
            (height + 2 * border - size) / step + 1,
            (width + 2 * border - size) / step + 1,
        );

        // Negative values only: a zero border would win a max pool.
        let shifted = tensor(&[2, 2, height, width], 80 + index as u64)
            .sub(&Tensor::scalar(3.0f32).unwrap())
            .unwrap();
        let point = wide(&shifted);

        for (name, pool) in [
            ("max", Pool::Max),
            (
                "average include-pad",
                Pool::Average(AverageDivisor::IncludePad),
            ),
            (
                "average exclude-pad",
                Pool::Average(AverageDivisor::ExcludePad),
            ),
        ] {
            let context = format!("{name} {geometry:?} {height}x{width}");
            let input = shifted.detach().requires_grad(true).unwrap();
            let output = pooled_tensor(&input, geometry, pool);
            assert_eq!(output.shape(), &[2, 2, oh, ow], "{context}: floor sizing");
            let reference = pool_reference(&point, (dims, geometry), pool);
            assert_close(
                &values(&output),
                &reference.values,
                &format!("{context}: value"),
            );

            output.square().unwrap().sum().unwrap().backward().unwrap();
            let loss = |x: &[f64]| -> f64 {
                pool_reference(x, (dims, geometry), pool)
                    .values
                    .iter()
                    .map(|value| value * value)
                    .sum()
            };

            let actual = gradient_values(&input);
            assert!(
                actual.iter().all(|value| value.is_finite()),
                "{context}: finite"
            );
            assert_gradient(
                &actual,
                &numeric_gradient(&loss, &point),
                &format!("{context}: gradient"),
            );
        }
    }
}

#[test]
fn average_divisors_differ_exactly_at_the_border_windows() {
    // A constant plane of 6s with border 1 and 3x3 windows at step 2 (floor: 3 x 3 windows of a
    // 5x5 plane): exclude-pad divides by the real count and returns 6 everywhere; include-pad
    // divides by 9, giving 6 * real / 9: corner windows cover 2x2 = 4 real elements, edge
    // windows 2x3 = 6, the centre 9.
    let plane = Tensor::full(&[1, 1, 5, 5], 6.0).unwrap();
    let window = Window { size: 3, step: 2 };
    let excluded = avg_pool2d(&plane, (window, 1), AverageDivisor::ExcludePad).unwrap();
    assert_eq!(values(&excluded), vec![6.0; 9]);
    let included = avg_pool2d(&plane, (window, 1), AverageDivisor::IncludePad).unwrap();
    let real = [4.0, 6.0, 4.0, 6.0, 9.0, 6.0, 4.0, 6.0, 4.0];
    let want: Vec<f64> = real.iter().map(|count| 6.0 * count / 9.0).collect();
    assert_close(&values(&included), &want, "include-pad divisor 9");

    // Without a border the two agree, and equal the unpadded mean pool bit for bit.
    let plain = mean_pool2d(&plane, window).unwrap();
    for divisor in [AverageDivisor::IncludePad, AverageDivisor::ExcludePad] {
        assert_eq!(
            bits(&avg_pool2d(&plane, (window, 0), divisor).unwrap()),
            bits(&plain)
        );
    }

    // The exclude-pad divisor is a constant: the gradient of a sum loss is 1 / (real count of
    // each covering window), checked against the f64 window definition.
    let input = Tensor::zeros(&[1, 1, 5, 5])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    avg_pool2d(&input, (window, 1), AverageDivisor::ExcludePad)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let reference = pool_reference(
        &[0.0; 25],
        ((1, 1, 5, 5), (3, 2, 1)),
        Pool::Average(AverageDivisor::ExcludePad),
    );

    let mut expected = vec![0.0; 25];
    for members in &reference.members {
        for &index in members {
            expected[index] += 1.0 / members.len() as f64;
        }
    }

    assert_gradient(
        &gradient_values(&input),
        &expected,
        "exclude-pad coverage gradient",
    );

    // Planted faults: the wrong divisor on the border windows fails the same check.
    assert_detected(
        "include-pad divisor used as exclude-pad",
        (
            close_to(&values(&excluded), &[6.0; 9]),
            close_to(&values(&included), &[6.0; 9]),
        ),
    );
}

#[test]
fn max_pool_padding_never_wins_ties_keep_the_first_element_and_overlaps_accumulate() {
    // All-negative input: -inf padding keeps the true maxima, zero padding would not.
    let negative = tensor(&[1, 1, 4, 4], 90)
        .sub(&Tensor::scalar(2.0f32).unwrap())
        .unwrap();
    let window = Window { size: 3, step: 1 };
    let ok = max_pool2d_padded(&negative, (window, 1)).unwrap();
    let reference = pool_reference(&wide(&negative), ((1, 1, 4, 4), (3, 1, 1)), Pool::Max);
    assert_close(&values(&ok), &reference.values, "negative padded max");
    let zero_padded = max_pool2d(&pad2d(&negative, 1, 0.0).unwrap(), window).unwrap();
    assert_detected(
        "zero padding of a max pool",
        (
            close_to(&values(&ok), &reference.values),
            close_to(&values(&zero_padded), &reference.values),
        ),
    );

    // A constant plane is all ties: every window routes its gradient to its first real element
    // in row-major order, and overlapping windows add. Compare with the f64 routing.
    let ones = Tensor::ones(&[1, 1, 3, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    max_pool2d_padded(&ones, (window, 1))
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let routed = pool_reference(&[1.0; 9], ((1, 1, 3, 3), (3, 1, 1)), Pool::Max);
    let mut expected = [0.0; 9];
    for &index in &routed.first_max {
        expected[index] += 1.0;
    }

    assert_eq!(
        gradient_values(&ones),
        expected
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        expected.iter().sum::<f64>(),
        9.0,
        "nine windows, one winner each"
    );
    assert_eq!(
        expected[0], 4.0,
        "the corner element is first in the four windows covering it"
    );

    // Overlapping maxima: one large element is chosen by every window that covers it.
    let mut peak = vec![0.0f32; 25];
    peak[12] = 5.0;
    let peak = Tensor::from_slice(&peak)
        .unwrap()
        .reshape(&[1, 1, 5, 5])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    max_pool2d(&peak, window)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut expected = vec![0.0f32; 25];
    expected[12] = 9.0;
    assert_eq!(
        gradient_values(&peak),
        expected,
        "nine windows choose the centre"
    );
}

#[test]
fn invalid_pooling_geometry_is_rejected_and_global_pooling_matches_f64() {
    let plane = tensor(&[1, 1, 4, 4], 91);
    let window = Window { size: 3, step: 1 };
    assert!(
        max_pool2d_padded(&plane, (window, 2)).is_err(),
        "border above half the window"
    );
    assert!(
        avg_pool2d(
            &plane,
            (Window { size: 2, step: 0 }, 0),
            AverageDivisor::IncludePad
        )
        .is_err()
    );

    // Global pooling: [N, C, H, W] -> [N, C].
    let input = tensor(&[2, 3, 3, 4], 92)
        .detach()
        .requires_grad(true)
        .unwrap();
    let data = wide(&input);
    let mean = global_mean_pool2d(&input).unwrap();
    let maxima = global_max_pool2d(&input).unwrap();
    assert_eq!(mean.shape(), &[2, 3]);
    assert_eq!(maxima.shape(), &[2, 3]);
    let planes: Vec<&[f64]> = data.chunks(12).collect();
    let want_mean: Vec<f64> = planes
        .iter()
        .map(|plane| plane.iter().sum::<f64>() / 12.0)
        .collect();
    let want_max: Vec<f64> = planes
        .iter()
        .map(|plane| plane.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        .collect();

    assert_close(&values(&mean), &want_mean, "global mean");
    assert_close(&values(&maxima), &want_max, "global max");

    mean.sum().unwrap().backward().unwrap();
    assert_gradient(
        &gradient_values(&input),
        &[1.0 / 12.0; 72],
        "global mean gradient",
    );
    input.zero_grad().unwrap();
    maxima.sum().unwrap().backward().unwrap();

    let mut routed = [0.0; 72];
    for (index, plane) in planes.iter().enumerate() {
        let first = (0..12).fold(
            0,
            |best, at| if plane[at] > plane[best] { at } else { best },
        );
        routed[index * 12 + first] = 1.0;
    }

    assert_gradient(&gradient_values(&input), &routed, "global max gradient");
}
