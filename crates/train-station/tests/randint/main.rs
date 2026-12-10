//! `randint` I64 core matrix on the public API. The documented definition, written here from the
//! stream words and not from the library: sample `i` of key `(seed, counter)` with
//! `width = high - low` (in `i128`, at most `2^64 - 1`) tries words
//! `word_r = mix(mix(seed) + (counter + i) * GOLDEN + r * SUBSTREAM)` for `r = 0, 1, ...`
//! (SplitMix64 finalizer, wrapping arithmetic), skips every word below
//! `threshold = 2^64 mod width` (the incomplete residue block), publishes
//! `low + word_r mod width` for the first accepted word and refuses the sample after 128
//! retries. No libm is involved, so the bytes are platform independent. Shapes, counter limits
//! and refusal order are in `shape`, width rows, retries and population counts in `widths`, and
//! failure recovery, worker teams and output properties in `execution`. The exhaustion path is
//! unreachable through this API (the per-word rejection probability is below one half), so its
//! publication and recovery contract is a unit test in `ops::shared::construction`.
mod execution;
mod shape;
mod widths;

use train_station::{GeneratorState, IntegerRange, Tensor};

pub(crate) const KEY: GeneratorState = GeneratorState::new(23).with_counter(7);
pub(crate) const SYMMETRIC: IntegerRange = IntegerRange::new(-7, 6);

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const SUBSTREAM: u64 = 0xd134_2543_de82_ef95;
const RETRY_BUDGET: u64 = 128;

fn mix(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

/// The stream word of one logical draw and substream (retry).
pub(crate) fn stream_word(seed: u64, draw: u64, retry: u64) -> u64 {
    mix(mix(seed)
        .wrapping_add(draw.wrapping_mul(GOLDEN))
        .wrapping_add(retry.wrapping_mul(SUBSTREAM)))
}

pub(crate) fn width(range: IntegerRange) -> u128 {
    (i128::from(range.high()) - i128::from(range.low())) as u128
}

/// Words below this value are skipped: the accepted words hold every residue equally often.
pub(crate) fn threshold(range: IntegerRange) -> u128 {
    (1u128 << 64) % width(range)
}

/// The value and the number of rejected words of one logical draw.
pub(crate) fn sample(seed: u64, draw: u64, range: IntegerRange) -> (i64, u64) {
    let (width, threshold) = (width(range), threshold(range));

    for retry in 0..RETRY_BUDGET {
        let word = u128::from(stream_word(seed, draw, retry));
        if word >= threshold {
            let offset = (word % width) as i128;
            return ((i128::from(range.low()) + offset) as i64, retry);
        }
    }

    panic!("a draw exhausted its retry budget: seed {seed} draw {draw} {range:?}");
}

/// The definition above for the first `count` samples of `key`.
pub(crate) fn definition(key: GeneratorState, range: IntegerRange, count: usize) -> Vec<i64> {
    (0..count as u64)
        .map(|index| sample(key.seed(), key.counter() + index, range).0)
        .collect()
}

pub(crate) fn values(shape: &[usize], key: GeneratorState, range: IntegerRange) -> Vec<i64> {
    Tensor::randint(shape, key, range)
        .unwrap()
        .to_vec::<i64>()
        .unwrap()
}

pub(crate) fn key(seed: u64, counter: u64) -> GeneratorState {
    GeneratorState::new(seed).with_counter(counter)
}

pub(crate) fn range(low: i64, high: i64) -> IntegerRange {
    IntegerRange::new(low, high)
}

#[test]
fn first_samples_equal_literal_stream_values() {
    // Values computed once by an independent program from the stream definition. Seed 0 counter 0
    // starts at the zero word, so the first sample of a width with `threshold > 0` must retry.
    #[rustfmt::skip]
    let rows: [(u64, u64, i64, i64, [i64; 4]); 18] = [
        (23, 7, -7, 6, [-4, -7, -7, -7]),
        (0, 0, 0, 10, [4, 5, 0, 9]),
        (0, 0, -1, 0, [-1, -1, -1, -1]),
        (23, 7, 0, 1, [0, 0, 0, 0]),
        (23, 7, 0, 2, [0, 0, 1, 1]),
        (23, 7, -100, -97, [-98, -100, -99, -100]),
        (23, 7, 0, 1 << 32, [3_564_784_846, 3_168_070_966, 453_119_135, 349_144_051]),
        (23, 7, i64::MIN, 0, [-8_559_448_300_682_851_122, -8_810_612_194_638_762_698, -6_412_161_618_699_744_097, -2_426_340_794_549_959_693]),
        (23, 7, i64::MIN, 1, [-7_273_427_439_981_054_161, -8_497_674_256_600_226_028, -430_374_205_180_240_711, -2_426_340_794_549_959_694]),
        (23, 7, i64::MIN, i64::MAX, [-8_559_448_300_682_851_122, -8_810_612_194_638_762_698, -6_412_161_618_699_744_097, 6_797_031_242_304_816_115]),
        (23, 7, i64::MIN + 1, i64::MAX, [-8_559_448_300_682_851_121, -8_810_612_194_638_762_697, -6_412_161_618_699_744_096, 6_797_031_242_304_816_116]),
        (0, 0, i64::MIN, i64::MAX, [3_266_188_656_289_967_596, 7_070_836_379_803_831_727, -1_263_085_514_660_420_108, -8_735_755_017_383_230_129]),
        (23, 7, i64::MAX - 3, i64::MAX, [i64::MAX - 1, i64::MAX - 3, i64::MAX - 2, i64::MAX - 3]),
        (23, 7, i64::MIN, i64::MIN + 3, [i64::MIN + 2, i64::MIN, i64::MIN + 1, i64::MIN]),
        (0xdead_beef, 1 << 40, -(1 << 62), (1 << 62) + 3, [-4_494_519_301_088_634_214, -1_607_334_240_072_129_473, 3_498_810_689_357_951_552, -2_241_217_800_783_028_590]),
        (23, 7, -(1 << 40), 0, [-967_097_824_050, -121_385_980_618, -21_021_717_345, -107_025_038_349]),
        (23, 7, -16, 16, [-2, 6, 15, 3]),
        (23, 7, 0, i64::MAX, [663_923_736_171_924_686, 412_759_842_216_013_110, 2_811_210_418_155_031_711, 6_797_031_242_304_816_116]),
    ];
    for (seed, counter, low, high, expected) in rows {
        let state = key(seed, counter);
        assert_eq!(
            values(&[4], state, range(low, high)),
            expected,
            "{seed} {counter} [{low}, {high})"
        );
    }
}

#[test]
fn samples_follow_the_definition_for_every_key_and_range() {
    let keys = [KEY, key(0, 0), key(u64::MAX, 0), key(1, u64::MAX - 1_001)];
    let ranges = [
        SYMMETRIC,
        range(0, 1),
        range(0, 2),
        range(-1, 0),
        range(i64::MIN, i64::MAX),
        range(i64::MIN, 0),
        range(i64::MIN, 1),
        range(i64::MAX - 3, i64::MAX),
        range(i64::MIN, i64::MIN + 3),
        range(0, 1 << 62),
        range(-(1 << 62), (1 << 62) + 3),
    ];
    for state in keys {
        for bounds in ranges {
            assert_eq!(
                values(&[1_000], state, bounds),
                definition(state, bounds, 1_000),
                "{state:?} {bounds:?}"
            );
        }
    }
}

#[test]
fn a_first_word_below_the_threshold_is_skipped_and_the_next_substream_word_is_used() {
    // Draw 0 of seed 0 has the zero word, which is below every positive threshold, so its sample
    // comes from substream word 1 of the same draw, not from the neighbouring counter.
    assert_eq!(stream_word(0, 0, 0), 0);
    let state = key(0, 0);

    for (bounds, retries) in [
        (range(0, 10), 1),
        (range(i64::MIN, i64::MAX), 1),
        (range(i64::MIN, 1), 1),
        (range(0, 16), 0),
        (range(0, 1), 0),
    ] {
        assert_eq!(sample(0, 0, bounds).1, retries, "{bounds:?}");
    }

    let published = values(&[1], state, range(0, 10))[0];
    assert_eq!(published, 4);
    assert_eq!(published as u64, stream_word(0, 0, 1) % 10);
    assert_ne!(published as u64, stream_word(0, 1, 0) % 10);

    // A power-of-two width has threshold zero: the zero word is accepted, and the sample is 0.
    assert_eq!(values(&[1], state, range(0, 16)), vec![0]);
    assert_eq!(values(&[1], state, range(i64::MIN, 0))[0], i64::MIN);
}
