//! Average pooling `divisor_override` (`avg_pool2d_with`) against an independent f64 window
//! sum: positive, negative, one and large values, precedence over the divisor choice, floor and
//! ceil sizing with a border, the zero rejection, failure state and planted faults.
mod support;

use train_station::Tensor;
use train_station_examples::layers::pooling::{
    AverageDivisor, AvgPoolOptions, Window, avg_pool2d, avg_pool2d_with,
};

use support::{
    assert_close, assert_detected, assert_gradient, bits, close_to, gradient_values, tensor,
    values, wide,
};

/// `(size, step, border, ceil_mode)`.
type Settings = (usize, usize, usize, bool);

fn options(
    (size, step, border, ceil_mode): Settings,
    divisor: AverageDivisor,
    divisor_override: Option<i64>,
) -> AvgPoolOptions {
    AvgPoolOptions {
        window: Window { size, step },
        border,
        divisor,
        divisor_override,
        ceil_mode,
    }
}

const BOTH: [AverageDivisor; 2] = [AverageDivisor::IncludePad, AverageDivisor::ExcludePad];

/// Windows along one axis (PyTorch's rule: floor, or ceil unless the last starts in the right
/// border), found by testing window starts in turn.
fn windows_along(length: usize, (size, step, border, ceil_mode): Settings) -> usize {
    let (size, step, border, length) = (size as i64, step as i64, border as i64, length as i64);
    let slack = length + 2 * border - size;
    let mut count = 0;

    loop {
        let start = count * step;
        let admitted = if ceil_mode {
            start - step < slack && start < length + border
        } else {
            start <= slack
        };
        if !admitted {
            break;
        }
        count += 1;
    }

    count as usize
}

/// Each window's real input rows and columns, plane-major.
fn real_windows(dims: [usize; 4], settings: Settings) -> (Vec<[usize; 5]>, [usize; 4]) {
    let [batch, channels, height, width] = dims;
    let (size, step, border, _) = settings;
    let (rows, columns) = (
        windows_along(height, settings),
        windows_along(width, settings),
    );

    let span = |output: usize, length: usize| {
        let first = (output * step) as i64 - border as i64;
        (
            first.max(0) as usize,
            (first + size as i64).min(length as i64) as usize,
        )
    };

    let mut found = Vec::new();
    for plane in 0..batch * channels {
        for row in 0..rows {
            for column in 0..columns {
                let (row_from, row_to) = span(row, height);
                let (column_from, column_to) = span(column, width);
                // [plane, row_from, row_to, column_from, column_to]
                found.push([plane, row_from, row_to, column_from, column_to]);
            }
        }
    }

    (found, [batch, channels, rows, columns])
}

/// Window sums and the gradient of `sum(output * seed)` for a fixed divisor `by`.
fn reference(
    input: &[f64],
    (dims, settings): ([usize; 4], Settings),
    (by, seed): (f64, &[f64]),
) -> (Vec<f64>, Vec<f64>, [usize; 4]) {
    let [_, _, height, width] = dims;
    let (found, shape) = real_windows(dims, settings);

    let mut sums = Vec::new();
    let mut gradient = vec![0.0; input.len()];

    for (window, weight) in found.iter().zip(seed) {
        let [plane, row_from, row_to, column_from, column_to] = *window;
        let mut sum = 0.0;

        for row in row_from..row_to {
            for column in column_from..column_to {
                let at = plane * height * width + row * width + column;
                sum += input[at];
                gradient[at] += weight / by;
            }
        }

        sums.push(sum);
    }

    (sums, gradient, shape)
}

fn checked((dims, settings): ([usize; 4], Settings), value: i64, seed_id: u64) {
    let context = format!("{dims:?} {settings:?} override {value}");
    let shifted = tensor(&dims, seed_id)
        .sub(&Tensor::scalar(0.5).unwrap())
        .unwrap();
    let input = shifted.detach().requires_grad(true).unwrap();

    let output = avg_pool2d_with(
        &input,
        &options(settings, AverageDivisor::IncludePad, Some(value)),
    )
    .unwrap();

    let count = real_windows(dims, settings).0.len();
    let seed = support::pseudo(seed_id + 700, count);
    let wide_seed: Vec<f64> = seed.iter().map(|&entry| f64::from(entry)).collect();

    let (sums, gradient, shape) = reference(
        &wide(&shifted),
        (dims, settings),
        (value as f64, &wide_seed),
    );

    assert_eq!(output.shape(), &shape, "{context}: output size");
    let expected: Vec<f64> = sums.iter().map(|sum| sum / value as f64).collect();
    assert_close(&values(&output), &expected, &format!("{context}: values"));

    let seed_tensor = Tensor::from_slice(&seed).unwrap().reshape(&shape).unwrap();
    output
        .mul(&seed_tensor)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_gradient(
        &gradient_values(&input),
        &gradient,
        &format!("{context}: gradient"),
    );
}

#[test]
fn override_matches_the_f64_window_sum_with_signed_seeded_gradients() {
    // Floor and ceil sizing, with and without a border, partial trailing windows, a corner window
    // of one real element, a ceil-only window larger than the input and height one.
    let cases: [([usize; 4], Settings); 9] = [
        ([1, 2, 6, 6], (2, 2, 0, false)),
        ([2, 1, 7, 6], (3, 2, 1, false)),
        ([1, 1, 5, 5], (2, 2, 0, true)),
        ([2, 2, 6, 7], (3, 2, 1, true)),
        ([1, 1, 4, 4], (3, 2, 1, true)),
        ([1, 1, 4, 4], (4, 4, 2, true)),
        ([1, 1, 2, 2], (3, 2, 0, true)),
        ([1, 2, 1, 3], (2, 3, 0, true)),
        ([1, 1, 7, 5], (3, 1, 1, false)),
    ];

    // Positive, one, negative, minus one, a value beyond the window area and a non-integer ratio.
    let values: [i64; 6] = [4, 1, -5, -1, 1000, 7];

    for (index, (dims, settings)) in cases.into_iter().enumerate() {
        for (which, value) in values.into_iter().enumerate() {
            checked(
                (dims, settings),
                value,
                1000 + 8 * index as u64 + which as u64,
            );
        }
    }
}

#[test]
fn override_takes_precedence_over_the_divisor_and_the_count_of_partial_windows() {
    // A 4x4 plane of ones, window 3, step 2, border 1, ceil: per axis the windows hold 2, 3 and 1
    // real elements. Include and exclude differ without an override; with one every window
    // divides by the same value, so the output is the real count over it.
    let ones = Tensor::ones(&[1, 1, 4, 4]).unwrap();
    let settings = (3, 2, 1, true);
    let counts = [2.0f64, 3.0, 1.0];

    let mut real = Vec::new();
    for rows in counts {
        for columns in counts {
            real.push(rows * columns);
        }
    }

    for value in [2i64, -2, 9] {
        let expected: Vec<f64> = real.iter().map(|count| count / value as f64).collect();
        let mut seen = Vec::new();

        for divisor in BOTH {
            let pooled = avg_pool2d_with(&ones, &options(settings, divisor, Some(value))).unwrap();
            assert_close(&values(&pooled), &expected, &format!("override {value}"));
            seen.push(bits(&pooled));
        }

        assert_eq!(seen[0], seen[1], "override {value}: divisor choice ignored");
    }

    let plain: Vec<Vec<u32>> = BOTH
        .into_iter()
        .map(|divisor| bits(&avg_pool2d_with(&ones, &options(settings, divisor, None)).unwrap()))
        .collect();
    assert_ne!(plain[0], plain[1], "no override: the divisors differ");
}

#[test]
fn override_equal_to_the_window_area_reproduces_include_pad_without_a_border() {
    // Without a border or a partial window the include-pad divisor is the window area, so
    // overriding with that area agrees with the existing helper.
    let input = tensor(&[2, 3, 6, 8], 1201);

    for (size, step) in [(2usize, 2usize), (3, 1), (2, 3)] {
        let window = Window { size, step };
        let plain = avg_pool2d(&input, (window, 0), AverageDivisor::IncludePad).unwrap();
        let area = (size * size) as i64;

        let overridden = avg_pool2d_with(
            &input,
            &options(
                (size, step, 0, false),
                AverageDivisor::ExcludePad,
                Some(area),
            ),
        )
        .unwrap();

        assert_eq!(plain.shape(), overridden.shape());
        assert_close(
            &values(&overridden),
            &wide(&plain),
            &format!("{size} {step}"),
        );
    }
}

#[test]
fn without_an_override_the_helper_is_unchanged_bit_for_bit() {
    let input = tensor(&[2, 3, 7, 6], 1301);

    for (size, step, border) in [(2usize, 2usize, 0usize), (3, 1, 1), (3, 2, 1)] {
        for divisor in BOTH {
            let floor = avg_pool2d(&input, (Window { size, step }, border), divisor).unwrap();
            let general =
                avg_pool2d_with(&input, &options((size, step, border, false), divisor, None))
                    .unwrap();
            assert_eq!(bits(&floor), bits(&general), "{size} {step} {border}");
        }
    }
}

#[test]
fn zero_is_rejected_everywhere_and_a_failed_call_leaves_no_gradient() {
    let plane = tensor(&[1, 1, 4, 4], 1401);

    for settings in [(2, 2, 0, false), (2, 2, 0, true), (3, 2, 1, true)] {
        for divisor in BOTH {
            assert!(
                avg_pool2d_with(&plane, &options(settings, divisor, Some(0))).is_err(),
                "{settings:?} {divisor:?}"
            );
            assert!(
                avg_pool2d_with(&plane, &options(settings, divisor, Some(1))).is_ok(),
                "{settings:?} {divisor:?}: nonzero control"
            );
        }
    }

    // Zero with an otherwise invalid option is still an error, never a panic.
    assert!(
        avg_pool2d_with(
            &tensor(&[4, 4], 1402),
            &options((2, 2, 0, false), AverageDivisor::IncludePad, Some(0))
        )
        .is_err()
    );

    // The failed call records nothing: a later valid call on the same leaf trains normally.
    let leaf = plane.detach().requires_grad(true).unwrap();
    assert!(
        avg_pool2d_with(
            &leaf,
            &options((2, 2, 0, false), AverageDivisor::IncludePad, Some(0))
        )
        .is_err()
    );
    assert!(leaf.grad().is_none(), "no gradient after a rejected call");

    let pooled = avg_pool2d_with(
        &leaf,
        &options((2, 2, 0, false), AverageDivisor::IncludePad, Some(-2)),
    )
    .unwrap();
    pooled.sum().unwrap().backward().unwrap();
    assert_gradient(&gradient_values(&leaf), &[-0.5; 16], "after the failure");

    // Other invalid options still fail with an override present.
    for settings in [
        (0, 2, 0, true),
        (2, 0, 0, true),
        (3, 1, 2, true),
        (5, 1, 0, false),
    ] {
        assert!(
            avg_pool2d_with(
                &plane,
                &options(settings, AverageDivisor::IncludePad, Some(2))
            )
            .is_err(),
            "{settings:?}"
        );
    }
}

#[test]
fn native_range_values_divide_in_single_precision_like_pytorch() {
    // PyTorch divides its f32 sum by the int64 converted to f32, so a huge divisor gives a tiny
    // value and the extremes stay finite with the right sign. Compare output * divisor (about
    // the window sum) so the check is relative, not swallowed by an absolute tolerance.
    let input = tensor(&[1, 1, 4, 4], 1501)
        .add(&Tensor::scalar(2.0).unwrap())
        .unwrap();

    let sums: Vec<f64> = {
        let data = wide(&input);
        vec![
            data[0] + data[1] + data[4] + data[5],
            data[2] + data[3] + data[6] + data[7],
            data[8] + data[9] + data[12] + data[13],
            data[10] + data[11] + data[14] + data[15],
        ]
    };

    for value in [i64::MAX, i64::MIN, 1 << 40, -(1 << 40), i64::MIN + 1] {
        let pooled = avg_pool2d_with(
            &input,
            &options((2, 2, 0, false), AverageDivisor::IncludePad, Some(value)),
        )
        .unwrap();

        let scale = f64::from(value as f32);
        let rescaled: Vec<f64> = values(&pooled)
            .iter()
            .map(|&entry| f64::from(entry) * scale)
            .collect();

        for (got, want) in rescaled.iter().zip(&sums) {
            assert!(
                (got - want).abs() <= 1e-5 * want.abs(),
                "{value}: window sum {got} vs {want}"
            );
        }

        assert!(
            values(&pooled)
                .iter()
                .all(|entry| entry.is_finite() && entry.is_sign_negative() == (value < 0)),
            "{value}: finite with the divisor's sign"
        );
    }
}

#[test]
fn infinities_and_signed_zero_follow_the_division() {
    let mut data = vec![1.0f32; 16];
    data[15] = f32::INFINITY;

    let input = Tensor::from_slice(&data)
        .unwrap()
        .reshape(&[1, 1, 4, 4])
        .unwrap();

    let settings = (2, 2, 0, false);
    let positive = values(
        &avg_pool2d_with(
            &input,
            &options(settings, AverageDivisor::IncludePad, Some(4)),
        )
        .unwrap(),
    );
    assert_eq!(positive, vec![1.0, 1.0, 1.0, f32::INFINITY]);

    let negative = values(
        &avg_pool2d_with(
            &input,
            &options(settings, AverageDivisor::IncludePad, Some(-4)),
        )
        .unwrap(),
    );
    assert_eq!(negative, vec![-1.0, -1.0, -1.0, f32::NEG_INFINITY]);

    // A zero sum over a negative divisor is negative zero, as in IEEE division.
    let zeros = Tensor::zeros(&[1, 1, 2, 2]).unwrap();
    let pooled = values(
        &avg_pool2d_with(
            &zeros,
            &options((2, 2, 0, false), AverageDivisor::IncludePad, Some(-3)),
        )
        .unwrap(),
    );
    assert!(
        pooled[0] == 0.0 && pooled[0].is_sign_negative(),
        "{pooled:?}"
    );
}

#[test]
fn planted_faults_in_the_override_are_detected() {
    let dims = [1, 2, 6, 6];
    let settings = (3, 2, 1, true);
    let input = tensor(&dims, 1601);
    let value = -3i64;
    let count = real_windows(dims, settings).0.len();
    let seed = vec![0.0f64; count];
    let (sums, _, shape) = reference(&wide(&input), (dims, settings), (value as f64, &seed));
    let expected: Vec<f64> = sums.iter().map(|sum| sum / value as f64).collect();
    let matches = |pooled: Tensor| pooled.shape() == shape && close_to(&values(&pooled), &expected);
    let run = |divisor, divisor_override| {
        avg_pool2d_with(&input, &options(settings, divisor, divisor_override)).unwrap()
    };
    let correct = run(AverageDivisor::IncludePad, Some(value));

    // The override ignored: the include-pad or exclude-pad divisor stays.
    for divisor in BOTH {
        assert_detected(
            "override ignored",
            (matches(correct.clone()), matches(run(divisor, None))),
        );
    }

    // The sign dropped (the magnitude used as the divisor).
    assert_detected(
        "sign dropped",
        (
            matches(correct.clone()),
            matches(run(AverageDivisor::IncludePad, Some(-value))),
        ),
    );

    // The override multiplied by the window area, a scaling fault.
    assert_detected(
        "wrong magnitude",
        (
            matches(correct),
            matches(run(AverageDivisor::IncludePad, Some(value * 9))),
        ),
    );
}
