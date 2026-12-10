//! Average pooling with `ceil_mode` (`avg_pool2d_with`) against an independent f64 window
//! definition: output sizes, both divisors at partial trailing windows, seeded gradients,
//! invalid and extreme options, floor-mode equality with `avg_pool2d` and planted faults.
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

fn options((size, step, border, ceil_mode): Settings, divisor: AverageDivisor) -> AvgPoolOptions {
    AvgPoolOptions {
        window: Window { size, step },
        border,
        divisor,
        divisor_override: None,
        ceil_mode,
    }
}

/// Number of windows along one axis, found by testing each window start in turn: a floor-mode
/// window must end inside the padded axis; a ceil-mode window must follow a window that fits
/// (or be the first) and start before the right border.
fn windows_along(length: usize, (size, step, border, ceil_mode): Settings) -> Option<usize> {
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

    (count > 0).then_some(count as usize)
}

/// One window's input indices (row range, column range), clipped to the input, and its divisor
/// under PyTorch's rule: `IncludePad` counts the window clipped to the input plus its border,
/// `ExcludePad` the input elements.
struct Window2d {
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
    divisor: f64,
}

fn clip(
    start: usize,
    (size, border, length): (usize, usize, usize),
) -> (std::ops::Range<usize>, usize) {
    let (start, border, length) = (start as i64, border as i64, length as i64);
    let first = start - border;
    let padded_end = (first + size as i64).min(length + border);
    let real = first.max(0)..(first + size as i64).min(length);

    (
        real.start as usize..real.end as usize,
        (padded_end - first) as usize,
    )
}

struct Reference {
    shape: [usize; 4],
    values: Vec<f64>,
    /// Per output (plane-major), its window and divisor.
    windows: Vec<(usize, Window2d)>,
}

fn reference(
    input: &[f64],
    (dims, settings): ([usize; 4], Settings),
    divisor: AverageDivisor,
) -> Reference {
    let [batch, channels, height, width] = dims;
    let (size, step, border, _) = settings;
    let rows = windows_along(height, settings).expect("rows fit");
    let columns = windows_along(width, settings).expect("columns fit");

    let mut output = Reference {
        shape: [batch, channels, rows, columns],
        values: Vec::new(),
        windows: Vec::new(),
    };

    for plane in 0..batch * channels {
        for row in 0..rows {
            for column in 0..columns {
                let (row_range, padded_rows) = clip(row * step, (size, border, height));
                let (column_range, padded_columns) = clip(column * step, (size, border, width));
                let real = row_range.len() * column_range.len();
                let divisor = match divisor {
                    AverageDivisor::IncludePad => (padded_rows * padded_columns) as f64,
                    AverageDivisor::ExcludePad => real as f64,
                };

                let mut sum = 0.0;
                for at_row in row_range.clone() {
                    for at_column in column_range.clone() {
                        sum += input[plane * height * width + at_row * width + at_column];
                    }
                }

                output.values.push(sum / divisor);
                output.windows.push((
                    plane,
                    Window2d {
                        rows: row_range,
                        columns: column_range,
                        divisor,
                    },
                ));
            }
        }
    }

    output
}

/// Gradient of `sum(output * seed)`: each element receives its window's seed over its divisor.
fn spread(reference: &Reference, seed: &[f64], dims: [usize; 4]) -> Vec<f64> {
    let [_, _, height, width] = dims;
    let mut gradient = vec![0.0; dims.iter().product()];

    for ((plane, window), &weight) in reference.windows.iter().zip(seed) {
        for row in window.rows.clone() {
            for column in window.columns.clone() {
                gradient[plane * height * width + row * width + column] += weight / window.divisor;
            }
        }
    }

    gradient
}

fn checked_pool((dims, settings): ([usize; 4], Settings), divisor: AverageDivisor, seed_id: u64) {
    let context = format!("{dims:?} {settings:?} {divisor:?}");

    // Mixed signs, so a missing or doubled element cannot hide in a zero.
    let shifted = tensor(&dims, seed_id)
        .sub(&Tensor::scalar(0.5).unwrap())
        .unwrap();
    let input = shifted.detach().requires_grad(true).unwrap();

    let output = avg_pool2d_with(&input, &options(settings, divisor)).unwrap();
    let expected = reference(&wide(&shifted), (dims, settings), divisor);

    assert_eq!(output.shape(), &expected.shape, "{context}: output size");
    assert_close(
        &values(&output),
        &expected.values,
        &format!("{context}: values"),
    );

    let seed = support::pseudo(seed_id + 500, expected.values.len());
    let seed_tensor = Tensor::from_slice(&seed)
        .unwrap()
        .reshape(&expected.shape)
        .unwrap();

    output
        .mul(&seed_tensor)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let wide_seed: Vec<f64> = seed.iter().map(|&value| f64::from(value)).collect();
    assert_gradient(
        &gradient_values(&input),
        &spread(&expected, &wide_seed, dims),
        &format!("{context}: gradient"),
    );
}

const BOTH: [AverageDivisor; 2] = [AverageDivisor::IncludePad, AverageDivisor::ExcludePad];

#[test]
fn ceil_mode_matches_the_f64_window_definition_for_both_divisors_with_seeded_gradients() {
    // Every case has a partial trailing window, a border, or both; the last two are ceil-only
    // windows larger than the input. (size, step, border, ceil_mode).
    let cases: [([usize; 4], Settings); 12] = [
        ([1, 2, 5, 5], (2, 2, 0, true)),
        ([2, 2, 6, 7], (3, 2, 1, true)),
        ([1, 1, 5, 5], (2, 2, 1, true)), // last window would start in the border
        ([1, 1, 4, 4], (3, 2, 1, true)), // corner window holds one real element
        ([2, 1, 8, 9], (3, 2, 1, true)),
        ([1, 2, 7, 6], (2, 3, 0, true)),
        ([2, 2, 6, 6], (3, 3, 1, true)), // divisible axis: ceil adds no window
        ([1, 1, 4, 4], (4, 4, 2, true)), // largest border
        ([1, 1, 7, 5], (3, 1, 1, true)), // unit step: ceil adds no window
        ([1, 1, 3, 3], (3, 2, 0, true)),
        ([1, 1, 2, 2], (3, 2, 0, true)), // ceil-only window larger than the input
        ([1, 2, 1, 3], (2, 3, 0, true)), // height one
    ];

    for (index, (dims, settings)) in cases.into_iter().enumerate() {
        for (which, divisor) in BOTH.into_iter().enumerate() {
            checked_pool(
                (dims, settings),
                divisor,
                900 + 2 * index as u64 + which as u64,
            );
        }
    }
}

#[test]
fn output_sizes_follow_the_pytorch_formula_at_the_edges() {
    // (length, settings, outputs), from PyTorch's `ceil((length + 2 * border - size) / step) + 1`,
    // minus one when the last ceil window starts in the right border.
    let cases: [(usize, Settings, usize); 8] = [
        (5, (2, 2, 0, false), 2),
        (5, (2, 2, 0, true), 3),
        (5, (2, 2, 1, true), 3),
        (6, (3, 2, 1, true), 4),
        (2, (3, 2, 0, true), 1),
        (6, (2, 2, 0, true), 3),
        (1, (1, 3, 0, true), 1),
        (4, (3, 2, 1, true), 3),
    ];

    for (length, settings, outputs) in cases {
        for divisor in BOTH {
            let input = tensor(&[1, 1, length, length], 41);
            let pooled = avg_pool2d_with(&input, &options(settings, divisor)).unwrap();
            assert_eq!(
                pooled.shape(),
                &[1, 1, outputs, outputs],
                "{length} {settings:?} {divisor:?}"
            );
        }

        assert_eq!(
            windows_along(length, settings),
            Some(outputs),
            "reference {length} {settings:?}"
        );
    }
}

#[test]
fn partial_trailing_windows_divide_as_pytorch_does_on_a_hand_checked_plane() {
    // A 4x4 plane of ones, window 3, step 2, border 1, ceil: three windows per axis starting at
    // input index -1, 1 and 3. The last covers one real element, the right border, and a tail
    // PyTorch does not count: include divides by 2 per axis, exclude by 1.
    let ones = Tensor::ones(&[1, 1, 4, 4]).unwrap();
    let included =
        avg_pool2d_with(&ones, &options((3, 2, 1, true), AverageDivisor::IncludePad)).unwrap();
    let excluded =
        avg_pool2d_with(&ones, &options((3, 2, 1, true), AverageDivisor::ExcludePad)).unwrap();

    assert_eq!(included.shape(), &[1, 1, 3, 3]);

    // Per axis, window by window: (real elements, divisor length) = (2, 3), (3, 3), (1, 2).
    let axis = [(2.0f64, 3.0f64), (3.0, 3.0), (1.0, 2.0)];
    let mut expected = Vec::new();
    for (real_rows, padded_rows) in axis {
        for (real_columns, padded_columns) in axis {
            expected.push(real_rows * real_columns / (padded_rows * padded_columns));
        }
    }

    assert_close(&values(&included), &expected, "include divisor");
    assert_eq!(values(&excluded), vec![1.0; 9], "exclude: mean of ones");
}

#[test]
fn without_ceil_mode_the_result_is_avg_pool2d_bit_for_bit() {
    let input = tensor(&[2, 3, 7, 6], 52);

    for (size, step, border) in [(2usize, 2usize, 0usize), (3, 1, 1), (3, 2, 1), (3, 2, 0)] {
        for divisor in BOTH {
            let floor = avg_pool2d(&input, (Window { size, step }, border), divisor).unwrap();
            let general =
                avg_pool2d_with(&input, &options((size, step, border, false), divisor)).unwrap();
            assert_eq!(floor.shape(), general.shape());
            assert_eq!(bits(&floor), bits(&general), "{size} {step} {border}");
        }
    }
}

#[test]
fn ceil_mode_without_a_partial_window_agrees_with_the_floor_result() {
    // 7x6 with window 3, step 1: ceil adds no window, so the values match the floor helper
    // (the plane sums are the same numbers divided by the same counts).
    let input = tensor(&[2, 2, 7, 6], 53);

    for divisor in BOTH {
        let floor = avg_pool2d(&input, (Window { size: 3, step: 1 }, 1), divisor).unwrap();
        let ceil = avg_pool2d_with(&input, &options((3, 1, 1, true), divisor)).unwrap();
        assert_eq!(floor.shape(), ceil.shape());
        assert_close(&values(&ceil), &wide(&floor), &format!("{divisor:?}"));
    }
}

#[test]
fn invalid_options_and_extreme_values_are_rejected_without_overflow() {
    let plane = tensor(&[1, 1, 4, 4], 71);

    let rejected = |input: &Tensor, settings: Settings| {
        BOTH.into_iter()
            .all(|divisor| avg_pool2d_with(input, &options(settings, divisor)).is_err())
    };

    assert!(rejected(&plane, (0, 2, 0, true)), "zero size");
    assert!(rejected(&plane, (2, 0, 0, true)), "zero step");
    assert!(rejected(&plane, (3, 1, 2, true)), "border above half");
    assert!(!rejected(&plane, (2, 2, 0, false)), "valid floor");
    assert!(rejected(&tensor(&[4, 4], 72), (2, 2, 0, true)), "rank 2");
    assert!(rejected(&tensor(&[1, 4, 4], 73), (2, 2, 0, true)), "rank 3");
    assert!(
        rejected(&tensor(&[4, 4], 72), (2, 2, 0, false)),
        "rank 2 floor"
    );
    assert!(
        rejected(&plane, (5, 1, 0, false)),
        "window above a floor input"
    );

    for extreme in [usize::MAX, usize::MAX / 2, 1 << 62] {
        assert!(rejected(&plane, (extreme, 1, 0, true)), "size {extreme}");
    }

    // A huge step keeps one window in either mode; nothing overflows.
    for ceil_mode in [false, true] {
        for divisor in BOTH {
            let pooled =
                avg_pool2d_with(&plane, &options((2, usize::MAX, 0, ceil_mode), divisor)).unwrap();
            assert_eq!(pooled.shape(), &[1, 1, 1, 1]);
        }
    }

    // A zero batch pools to a zero batch.
    let none = Tensor::zeros(&[0, 2, 5, 5]).unwrap();
    let pooled =
        avg_pool2d_with(&none, &options((2, 2, 0, true), AverageDivisor::ExcludePad)).unwrap();
    assert_eq!(pooled.shape(), &[0, 2, 3, 3]);
}

#[test]
fn nonfinite_inputs_follow_the_window_arithmetic() {
    // One infinity in the trailing partial window reaches its output only; the signed zero of
    // an all-zero negative window keeps its sign class through the sum.
    let mut data = vec![1.0f32; 25];
    data[24] = f32::INFINITY;
    let input = Tensor::from_slice(&data)
        .unwrap()
        .reshape(&[1, 1, 5, 5])
        .unwrap();

    for divisor in BOTH {
        let pooled = values(&avg_pool2d_with(&input, &options((2, 2, 0, true), divisor)).unwrap());
        assert_eq!(pooled.len(), 9);
        assert_eq!(pooled[8], f32::INFINITY, "{divisor:?} tail window");
        assert!(pooled[..8].iter().all(|value| *value == 1.0), "{divisor:?}");
    }

    let zeros = Tensor::full(&[1, 1, 3, 3], -0.0).unwrap();
    let pooled = values(
        &avg_pool2d_with(
            &zeros,
            &options((2, 2, 0, true), AverageDivisor::ExcludePad),
        )
        .unwrap(),
    );
    assert!(pooled.iter().all(|value| *value == 0.0), "{pooled:?}");
}

#[test]
fn planted_faults_in_the_tail_divisor_and_ceil_sizing_are_detected() {
    let dims = [1, 1, 6, 6];
    let input = tensor(&dims, 81);
    let settings = (3, 2, 1, true);

    for divisor in BOTH {
        let expected = reference(&wide(&input), (dims, settings), divisor);
        let matches = |pooled: Tensor| {
            pooled.shape() == expected.shape && close_to(&values(&pooled), &expected.values)
        };

        let correct = avg_pool2d_with(&input, &options(settings, divisor)).unwrap();

        // Ceil mode dropped: the trailing windows disappear.
        let floor = avg_pool2d_with(&input, &options((3, 2, 1, false), divisor)).unwrap();
        assert_detected(
            "ceil mode ignored",
            (matches(correct.clone()), matches(floor)),
        );
    }

    // The other divisor in place of the requested one.
    let expected = reference(&wide(&input), (dims, settings), AverageDivisor::IncludePad);
    let matches = |pooled: Tensor| {
        pooled.shape() == expected.shape && close_to(&values(&pooled), &expected.values)
    };

    let correct = avg_pool2d_with(&input, &options(settings, AverageDivisor::IncludePad)).unwrap();
    let correct_include = correct.clone();
    let swapped = avg_pool2d_with(&input, &options(settings, AverageDivisor::ExcludePad)).unwrap();
    assert_detected("divisors swapped", (matches(correct), matches(swapped)));

    // The full window area as divisor at partial windows (the fault a plain mean makes): every
    // border or tail window comes out too small.
    let full: Vec<f64> = expected
        .windows
        .iter()
        .zip(&expected.values)
        .map(|((_, window), value)| value * window.divisor / 9.0)
        .collect();
    let pooled = values(&correct_include);
    let full_values =
        |full: &[f64]| -> Vec<f32> { full.iter().map(|&value| value as f32).collect() };

    assert_detected(
        "full-window divisor at partial windows",
        (
            close_to(&pooled, &expected.values),
            close_to(&full_values(&full), &expected.values),
        ),
    );
}
