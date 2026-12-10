//! Max pooling with `ceil_mode` and window dilation (`max_pool2d_with`) against an independent
//! f64 window definition: output sizes, values, seeded gradients, ties, `-inf` padding of
//! negative inputs, invalid and extreme options.
mod support;

use train_station::Tensor;
use train_station_examples::layers::pooling::{
    MaxPoolOptions, Window, max_pool2d_padded, max_pool2d_with,
};

use support::{
    assert_close, assert_detected, assert_gradient, bits, gradient_values, tensor, values, wide,
};

/// `(size, step, border, dilation, ceil_mode)`.
type Options = (usize, usize, usize, usize, bool);

fn options((size, step, border, dilation, ceil_mode): Options) -> MaxPoolOptions {
    MaxPoolOptions {
        window: Window { size, step },
        border,
        dilation,
        ceil_mode,
    }
}

/// Number of windows along one axis, found by testing each window start in turn: a floor-mode
/// window must end inside the padded axis; a ceil-mode window must follow a window that fits
/// (or be the first) and start before the right border.
fn windows_along(
    length: usize,
    (size, step, border, dilation, ceil_mode): Options,
) -> Option<usize> {
    let (size, step, border, dilation) = (size as i64, step as i64, border as i64, dilation as i64);
    let length = length as i64;
    let extent = dilation * (size - 1) + 1;
    let slack = length + 2 * border - extent;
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

struct Reference {
    shape: [usize; 4],
    values: Vec<f64>,
    /// Per output, the input index of the first maximum; `None` when every tap is padding.
    source: Vec<Option<usize>>,
}

fn reference(input: &[f64], dims: [usize; 4], settings: Options) -> Reference {
    let [batch, channels, height, width] = dims;
    let (size, step, border, dilation, _) = settings;
    let rows = windows_along(height, settings).expect("rows fit");
    let columns = windows_along(width, settings).expect("columns fit");

    let mut output = Reference {
        shape: [batch, channels, rows, columns],
        values: Vec::new(),
        source: Vec::new(),
    };

    for plane in 0..batch * channels {
        for row in 0..rows {
            for column in 0..columns {
                let mut best: Option<(f64, usize)> = None;

                for tap_row in 0..size {
                    for tap_column in 0..size {
                        let at_row = (row * step + tap_row * dilation) as i64 - border as i64;
                        let at_column =
                            (column * step + tap_column * dilation) as i64 - border as i64;

                        if !(0..height as i64).contains(&at_row)
                            || !(0..width as i64).contains(&at_column)
                        {
                            continue;
                        }

                        let index =
                            plane * height * width + at_row as usize * width + at_column as usize;
                        if best.is_none_or(|(value, _)| input[index] > value) {
                            best = Some((input[index], index));
                        }
                    }
                }

                output
                    .values
                    .push(best.map_or(f64::NEG_INFINITY, |(value, _)| value));
                output.source.push(best.map(|(_, index)| index));
            }
        }
    }

    output
}

/// Gradient of `sum(output * seed)`: each seed goes to its window's first maximum.
fn routed(source: &[Option<usize>], seed: &[f64], count: usize) -> Vec<f64> {
    let mut gradient = vec![0.0; count];

    for (&index, &weight) in source.iter().zip(seed) {
        if let Some(index) = index {
            gradient[index] += weight;
        }
    }

    gradient
}

fn checked_pool((dims, settings): ([usize; 4], Options), offset: f32, seed_id: u64) {
    let context = format!("{dims:?} {settings:?}");
    let shifted = tensor(&dims, seed_id)
        .sub(&Tensor::scalar(offset).unwrap())
        .unwrap();
    let input = shifted.detach().requires_grad(true).unwrap();

    let output = max_pool2d_with(&input, &options(settings)).unwrap();
    let expected = reference(&wide(&shifted), dims, settings);

    assert_eq!(output.shape(), &expected.shape, "{context}: output size");
    assert_close(
        &values(&output),
        &expected.values,
        &format!("{context}: values"),
    );

    // Signed, nonuniform seeds so a misrouted gradient cannot cancel.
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
    let count = dims.iter().product();

    assert_gradient(
        &gradient_values(&input),
        &routed(&expected.source, &wide_seed, count),
        &format!("{context}: gradient"),
    );
}

#[test]
fn ceil_mode_and_dilation_match_the_f64_window_definition_with_seeded_gradients() {
    // Negative inputs, so a zero or missing border would win; every case has overlapping or
    // trailing windows. (size, step, border, dilation, ceil_mode).
    let cases: [([usize; 4], Options); 12] = [
        ([1, 2, 5, 5], (2, 2, 0, 1, true)), // ceil tail: 3 windows, floor has 2
        ([2, 2, 6, 7], (3, 2, 1, 1, true)), // border plus a ceil tail
        ([1, 1, 5, 5], (2, 2, 1, 1, true)), // last window would start in the border
        ([1, 2, 7, 7], (3, 1, 0, 2, false)), // dilation only
        ([2, 1, 8, 9], (3, 2, 0, 2, false)),
        ([1, 2, 9, 8], (3, 2, 1, 2, true)), // both options with a border
        ([1, 1, 7, 6], (2, 3, 0, 3, true)), // step above the dilated extent
        ([2, 2, 6, 6], (3, 3, 1, 1, true)), // ceil with a divisible axis
        ([1, 1, 4, 4], (4, 4, 2, 1, true)), // largest border
        ([1, 1, 7, 5], (3, 1, 1, 3, true)),
        ([1, 1, 3, 3], (3, 2, 0, 1, true)),
        ([1, 1, 2, 2], (3, 2, 0, 1, true)), // ceil-only window larger than the input
    ];

    for (index, (dims, settings)) in cases.into_iter().enumerate() {
        checked_pool((dims, settings), 3.0, 700 + index as u64);
    }
}

#[test]
fn output_sizes_follow_the_pytorch_formula_at_the_edges() {
    // (length, size, step, border, dilation, ceil_mode, outputs), from PyTorch's
    // `floor_or_ceil((length + 2 * border - dilation * (size - 1) - 1) / step) + 1`, minus one
    // when the last ceil window starts in the right border.
    let cases: [(usize, Options, usize); 9] = [
        (5, (2, 2, 0, 1, false), 2),
        (5, (2, 2, 0, 1, true), 3),
        (5, (2, 2, 1, 1, true), 3),
        (6, (3, 2, 1, 1, true), 4),
        (7, (3, 1, 0, 2, false), 3),
        (3, (2, 1, 1, 4, false), 1),
        (2, (3, 2, 0, 1, true), 1),
        (6, (2, 2, 0, 1, true), 3),
        (1, (1, 3, 0, 1, true), 1),
    ];

    for (length, settings, outputs) in cases {
        let input = tensor(&[1, 1, length, length], 41);
        let pooled = max_pool2d_with(&input, &options(settings)).unwrap();
        assert_eq!(
            pooled.shape(),
            &[1, 1, outputs, outputs],
            "{length} {settings:?}"
        );
        assert_eq!(
            windows_along(length, settings),
            Some(outputs),
            "reference {length} {settings:?}"
        );
    }
}

#[test]
fn default_options_reproduce_the_floor_helper_bit_for_bit() {
    let input = tensor(&[2, 3, 7, 6], 52);
    for (size, step, border) in [(2usize, 2usize, 0usize), (3, 1, 1), (3, 2, 1), (3, 2, 0)] {
        let window = Window { size, step };
        let floor = max_pool2d_padded(&input, (window, border)).unwrap();
        let general = max_pool2d_with(&input, &options((size, step, border, 1, false))).unwrap();
        assert_eq!(floor.shape(), general.shape());
        assert_eq!(bits(&floor), bits(&general), "{size} {step} {border}");
    }
}

#[test]
fn ties_keep_the_first_tap_and_a_window_of_only_border_gives_negative_infinity() {
    // A constant input: every tap ties, so each window routes its seed to its first real tap.
    let flat = Tensor::full(&[1, 1, 5, 5], -2.0)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let pooled = max_pool2d_with(&flat, &options((3, 2, 0, 2, true))).unwrap();
    assert_eq!(pooled.shape(), &[1, 1, 1, 1]);

    pooled.sum().unwrap().backward().unwrap();
    let mut expected = vec![0.0f32; 25];
    expected[0] = 1.0;

    assert_eq!(
        gradient_values(&flat),
        expected,
        "first tap of the dilated window"
    );

    // Length 3, size 2, dilation 4, border 1: the single window's taps are both border.
    let small = tensor(&[1, 1, 3, 3], 61).requires_grad(true).unwrap();
    let empty_window = max_pool2d_with(&small, &options((2, 1, 1, 4, false))).unwrap();
    assert_eq!(empty_window.shape(), &[1, 1, 1, 1]);
    assert_eq!(values(&empty_window), vec![f32::NEG_INFINITY]);

    empty_window.sum().unwrap().backward().unwrap();
    assert_eq!(
        gradient_values(&small),
        vec![0.0; 9],
        "no gradient reaches a border tap"
    );
}

#[test]
fn signed_seeds_route_exactly_to_first_real_taps_across_padded_ties_and_planes() {
    let dims = [2, 2, 4, 4];
    for settings in [(3, 1, 1, 1, false), (2, 1, 1, 2, false), (3, 2, 1, 1, true)] {
        for value in [-2.0, f32::NEG_INFINITY] {
            let input = Tensor::full(&dims, value)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = max_pool2d_with(&input, &options(settings)).unwrap();
            let expected = reference(&vec![f64::from(value); 64], dims, settings);
            assert_eq!(output.shape(), expected.shape);
            assert_eq!(values(&output), vec![value; expected.values.len()]);

            // Dyadic seeds make every accumulation exact while distinguishing windows and planes.
            let seed: Vec<f64> = (0..expected.values.len())
                .map(|index| {
                    let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
                    sign * (index + 1) as f64 / 8.0
                })
                .collect();
            let seed_values: Vec<f32> = seed.iter().map(|&weight| weight as f32).collect();
            let seed_tensor = Tensor::from_slice(&seed_values)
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

            let gradient = routed(&expected.source, &seed, 64);
            let actual: Vec<f64> = gradient_values(&input).into_iter().map(f64::from).collect();
            assert_eq!(actual, gradient, "{settings:?} {value}");

            let shifted: Vec<Option<usize>> = expected
                .source
                .iter()
                .map(|source| source.map(|index| index / 16 * 16 + (index + 1) % 16))
                .collect();

            assert_detected(
                "first-real-tap route shifted",
                (actual == gradient, routed(&shifted, &seed, 64) == gradient),
            );

            if settings.1 == 1 {
                let mut overwritten = vec![0.0; 64];
                for (&source, &weight) in expected.source.iter().zip(&seed) {
                    overwritten[source.unwrap()] = weight;
                }
                assert_detected(
                    "overlapping seeds overwritten",
                    (actual == gradient, overwritten == gradient),
                );
            }
        }
    }
}

#[test]
fn invalid_options_and_extreme_values_are_rejected_without_overflow() {
    let plane = tensor(&[1, 1, 4, 4], 71);
    let rejected =
        |input: &Tensor, settings: Options| max_pool2d_with(input, &options(settings)).is_err();

    assert!(rejected(&plane, (2, 2, 0, 0, false)), "zero dilation");
    assert!(rejected(&plane, (0, 2, 0, 1, true)), "zero size");
    assert!(rejected(&plane, (2, 0, 0, 1, true)), "zero step");
    assert!(
        rejected(&plane, (3, 1, 2, 1, true)),
        "border above half the window"
    );
    assert!(
        rejected(&plane, (2, 1, 0, 4, false)),
        "dilated window larger than the floor input"
    );
    assert!(
        rejected(&tensor(&[4, 4], 72), (2, 2, 0, 1, false)),
        "rank 2"
    );
    assert!(
        rejected(&tensor(&[1, 4, 4], 73), (2, 2, 0, 1, false)),
        "rank 3"
    );

    for extreme in [usize::MAX, usize::MAX / 2, 1 << 62] {
        assert!(
            rejected(&plane, (extreme, 1, 0, 1, false)),
            "size {extreme}"
        );
        assert!(
            rejected(&plane, (2, 1, 0, extreme, true)),
            "dilation {extreme}"
        );
    }

    // A huge step keeps one window in either mode; nothing overflows.
    for ceil_mode in [false, true] {
        let pooled = max_pool2d_with(&plane, &options((2, usize::MAX, 0, 1, ceil_mode))).unwrap();
        assert_eq!(pooled.shape(), &[1, 1, 1, 1]);
    }

    // A zero batch pools to a zero batch.
    let none = Tensor::zeros(&[0, 2, 5, 5]).unwrap();
    let pooled = max_pool2d_with(&none, &options((2, 2, 0, 1, true))).unwrap();
    assert_eq!(pooled.shape(), &[0, 2, 3, 3]);
}

#[test]
fn planted_faults_in_dilation_and_ceil_padding_are_detected() {
    let dims = [1, 1, 8, 8];
    let negative = tensor(&dims, 81)
        .sub(&Tensor::scalar(3.0f32).unwrap())
        .unwrap();
    let settings = (3, 2, 0, 2, true);

    let expected = reference(&wide(&negative), dims, settings);
    let matches = |pooled: Tensor| {
        pooled.shape() == expected.shape && support::close_to(&values(&pooled), &expected.values)
    };
    let correct = max_pool2d_with(&negative, &options(settings)).unwrap();

    // Dilation ignored.
    let ignored = max_pool2d_with(&negative, &options((3, 2, 0, 1, true))).unwrap();
    assert_detected(
        "dilation ignored",
        (matches(correct.clone()), matches(ignored)),
    );

    // Ceil mode dropped: the trailing window disappears.
    let floor = max_pool2d_with(&negative, &options((3, 2, 0, 2, false))).unwrap();
    assert_detected("ceil mode ignored", (matches(correct), matches(floor)));
}
