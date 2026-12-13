//! Widths against the independent definition (rejection threshold, retries, `i128` base), exact
//! population counts, endpoint-bit key distinctness and the bound on every published value.
use train_station::{BuiltinCpuProvider, IntegerRange, Runtime, Tensor};

use super::{
    KEY, SYMMETRIC, definition, key, range, sample, stream_word, threshold, values, width,
};

const MIN: i64 = i64::MIN;
const MAX: i64 = i64::MAX;

#[test]
fn threshold_is_the_incomplete_residue_block_of_each_width() {
    // `2^64 mod width`: zero for a power of two, the maximum below one half at `2^63 + 1`.
    for (bounds, expected) in [
        (range(0, 1), 0),
        (range(0, 2), 0),
        (range(0, 3), 1),
        (range(0, 7), 2),
        (range(-7, 6), 3),
        (range(0, 10), 6),
        (range(0, 1 << 32), 0),
        (range(MIN, 0), 0),
        (range(0, MAX), 2),
        (range(MIN, 1), (1 << 63) - 1),
        (range(MIN, MAX), 1),
        (range(MIN + 1, MAX), 2),
    ] {
        assert_eq!(threshold(bounds), expected, "{bounds:?}");
        assert!(threshold(bounds) < width(bounds).max(2), "{bounds:?}");
        // The accepted words hold every residue exactly `(2^64 - threshold) / width` times.
        assert_eq!(((1u128 << 64) - threshold(bounds)) % width(bounds), 0);
    }

    assert_eq!(width(range(MIN, MAX)), u128::from(u64::MAX));
    assert_eq!(width(range(MIN, 1)), (1 << 63) + 1);
}

#[test]
fn published_values_are_in_range_for_wide_and_narrow_widths_with_extreme_bases() {
    let ranges: [IntegerRange; 12] = [
        range(0, 1),
        range(MAX - 1, MAX),
        range(MIN, MIN + 1),
        range(-1, 1),
        range(MIN, MAX),
        range(MIN, 0),
        range(MIN, 1),
        range(MIN + 1, MAX),
        range(-(1 << 62), (1 << 62) + 3),
        range(MAX - 1_000_003, MAX),
        range(MIN, MIN + 1_000_003),
        range(0, MAX),
    ];
    for bounds in ranges {
        let samples = values(&[4_099], KEY, bounds);
        assert_eq!(samples, definition(KEY, bounds, 4_099), "{bounds:?}");
        assert!(
            samples
                .iter()
                .all(|&value| bounds.low() <= value && value < bounds.high()),
            "{bounds:?}"
        );
    }
}

#[test]
fn a_wide_range_uses_the_whole_i64_span_without_an_i64_addition() {
    // `low + offset` overflows `i64` for these draws; the published value is the `i128` sum.
    let bounds = range(MIN, MAX);
    let samples = values(&[4_099], KEY, bounds);
    assert!(samples.iter().any(|&value| value < -(1 << 62)));
    assert!(samples.iter().any(|&value| value > 1 << 62));

    for index in 0..4_099u64 {
        let offset = stream_word(KEY.seed(), KEY.counter() + index, 0);
        if offset >= 1 {
            let expected = (i128::from(MIN) + i128::from(offset % u64::MAX)) as i64;
            assert_eq!(samples[index as usize], expected, "{index}");
        }
    }
}

#[test]
fn retries_use_the_next_substream_word_of_the_same_draw() {
    // At width `2^63 + 1` half of the words are rejected, so a prefix exercises retries 0..11.
    // The counts were computed once by an independent program for 10,000 draws of key (23, 7).
    let bounds = range(MIN, 1);
    let mut counts = [0usize; 6];
    let mut deeper = 0;

    for index in 0..10_000u64 {
        let retries = sample(KEY.seed(), KEY.counter() + index, bounds).1 as usize;
        match counts.get_mut(retries) {
            Some(count) => *count += 1,
            None => deeper += 1,
        }
    }

    assert_eq!(counts, [4_969, 2_530, 1_230, 617, 333, 159]);
    assert_eq!(deeper, 162);

    // The library publishes the definition's value for all of them, so each retry reads word `r`
    // of its own draw: never a neighbouring counter and never a different substream index.
    let published = values(&[10_000], KEY, bounds);
    assert_eq!(published, definition(KEY, bounds, 10_000));
    let retried = (0..10_000u64)
        .filter(|&index| sample(KEY.seed(), KEY.counter() + index, bounds).1 >= 2)
        .collect::<Vec<_>>();
    assert_eq!(retried.len(), 1_230 + 617 + 333 + 159 + 162);

    for index in retried {
        let draw = KEY.counter() + index;
        let (value, retries) = sample(KEY.seed(), draw, bounds);
        assert_eq!(published[index as usize], value);
        let neighbour = stream_word(KEY.seed(), draw + 1, 0) as u128 % width(bounds);
        assert_ne!(
            i128::from(published[index as usize]),
            i128::from(MIN) + neighbour as i128,
            "{index} after {retries} retries"
        );
    }
}

#[test]
fn small_widths_hold_exact_residue_counts() {
    // Counted once by an independent program: key (23, 7), 7,000 samples of `[0, 7)`.
    let mut sevens = [0usize; 7];
    for value in values(&[7_000], KEY, range(0, 7)) {
        sevens[value as usize] += 1;
    }
    assert_eq!(sevens, [1_025, 999, 944, 990, 1_016, 1_001, 1_025]);

    // Key (5, 0), 10,000 samples of `[-3, 7)`: width 10 rejects the first six words' block.
    let mut tens = [0usize; 10];
    for value in values(&[10_000], key(5, 0), range(-3, 7)) {
        tens[(value + 3) as usize] += 1;
    }
    assert_eq!(
        tens,
        [1_047, 969, 989, 1_014, 993, 993, 997, 1_026, 977, 995]
    );

    // A width of one has one residue.
    assert!(
        values(&[100], KEY, range(-9, -8))
            .iter()
            .all(|&value| value == -9)
    );
    assert_eq!(values(&[100], KEY, SYMMETRIC).len(), 100);
}

#[test]
fn a_one_bit_endpoint_difference_changes_the_key_without_aliasing_in_one_runtime() {
    // Operation keys are not public. Tensors built in one runtime must still never reuse one
    // another's result, so ranges differing in one bit of either endpoint (and shapes with the
    // same count) are evaluated together and each equals its own definition.
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let cases: Vec<(Vec<usize>, IntegerRange)> = vec![
        (vec![6], range(0, 1 << 40)),
        (vec![6], range(1, 1 << 40)),
        (vec![6], range(0, (1 << 40) + 1)),
        (vec![6], range(1 << 62, (1 << 62) + (1 << 40))),
        (vec![6], range(0, MAX)),
        (vec![6], range(0, MAX - 1)),
        (vec![6], range(MIN, MAX)),
        (vec![6], range(MIN + 1, MAX)),
        (vec![2, 3], range(0, 1 << 40)),
        (vec![3, 2], range(0, 1 << 40)),
    ];
    runtime.enter(|| {
        let tensors = cases
            .iter()
            .map(|(shape, bounds)| Tensor::randint(shape, KEY, *bounds).unwrap())
            .collect::<Vec<_>>();

        for (tensor, (shape, bounds)) in tensors.iter().zip(&cases) {
            let expected = definition(KEY, *bounds, 6);
            assert_eq!(
                tensor.to_vec::<i64>().unwrap(),
                expected,
                "{shape:?} {bounds:?}"
            );
        }
    });
}
