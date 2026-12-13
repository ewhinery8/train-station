//! `normal` F32 core matrix on the public API. The documented definition, written here from the
//! stream words and not from the library: sample `i` of key `(seed, counter)` draws two words
//! `word_r = mix(mix(seed) + (counter + i) * GOLDEN + r * SUBSTREAM)` for `r = 0, 1` (SplitMix64
//! finalizer, wrapping arithmetic), forms `first = ((word_0 >> 11) + 1) / 2^53` (in `(0, 1]`, so
//! the logarithm is finite) and `angle = (word_1 >> 11) * TAU / 2^53`, takes one Box-Muller
//! output `standard = sqrt(-2 ln first) * cos(angle)` and publishes
//! `f32(f64(loc) + f64(scale) * standard)` with one rounding and no repair. Zero scale publishes
//! `loc` bit for bit. `ln`, `sqrt` and `cos` are the standard library's, so exact bytes are
//! claimed for one target/libm build only. Shapes, counter limits and refusal order are in
//! `shape`, parameter domains, overflow and population windows in `parameters`, failure recovery,
//! worker teams and output properties in `execution`.
mod execution;
mod parameters;
mod shape;

use train_station::{Distribution, GeneratorState, Tensor};

pub(crate) const KEY: GeneratorState = GeneratorState::new(23).with_counter(7);
pub(crate) const UNIT: Distribution = Distribution::normal(0.0, 1.0);

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const SUBSTREAM: u64 = 0xd134_2543_de82_ef95;
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// Largest possible `|standard|`: `first` is at least `2^-53`, and `|cos| <= 1`.
pub(crate) fn standard_bound() -> f64 {
    (-2.0 * (1.0 / TWO_POW_53).ln()).sqrt()
}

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

/// The unit-normal value of one logical draw.
pub(crate) fn standard(seed: u64, draw: u64) -> f64 {
    let first = ((stream_word(seed, draw, 0) >> 11) + 1) as f64 / TWO_POW_53;
    let angle = (stream_word(seed, draw, 1) >> 11) as f64 / TWO_POW_53 * std::f64::consts::TAU;

    (-2.0 * first.ln()).sqrt() * angle.cos()
}

/// The definition above for the first `count` samples of `key`.
pub(crate) fn definition(key: GeneratorState, dist: Distribution, count: usize) -> Vec<f32> {
    (0..count as u64)
        .map(|index| {
            if dist.scale() == 0.0 {
                return dist.loc() as f32;
            }
            (dist.loc() + dist.scale() * standard(key.seed(), key.counter() + index)) as f32
        })
        .collect()
}

/// Builds the tensor and returns its F32 bit patterns.
pub(crate) fn bits(shape: &[usize], key: GeneratorState, dist: Distribution) -> Vec<u32> {
    Tensor::normal(shape, key, dist)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// F32 bit patterns of a list of values.
pub(crate) fn of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

pub(crate) fn key(seed: u64, counter: u64) -> GeneratorState {
    GeneratorState::new(seed).with_counter(counter)
}

pub(crate) fn pair(loc: f32, scale: f32) -> Distribution {
    Distribution::normal(f64::from(loc), f64::from(scale))
}

#[test]
fn first_samples_equal_literal_stream_values() {
    // Values computed once by an independent program from the stream definition. Seed 0
    // counter 0 starts at the zero word, so its first `first` is the smallest, `2^-53`.
    assert_eq!(
        bits(&[4], key(0, 0), UNIT),
        vec![0xc072_b465, 0x3ef5_3d42, 0xbc2f_c8e1, 0x3fa3_b9c8]
    );
    assert_eq!(
        bits(&[4], KEY, UNIT),
        vec![0xc001_f26c, 0xc02b_1175, 0x3f5b_47a3, 0x3f07_f44f]
    );
    assert_eq!(
        bits(&[4], KEY, pair(-1.0, 2.0)),
        vec![0xc0a1_f26c, 0xc0cb_1175, 0x3f36_8f46, 0x3d7e_89df]
    );
    assert_eq!(
        bits(&[4], key(0xdead_beef, 1 << 40), pair(3.0, 0.5)),
        vec![0x4062_ef01, 0x4047_3612, 0x4064_1778, 0x3fde_f74c]
    );
}

#[test]
fn samples_follow_the_definition_for_every_key_and_pair() {
    let keys = [KEY, key(0, 0), key(u64::MAX, 0), key(1, u64::MAX - 1_001)];
    let pairs = [
        UNIT,
        pair(-1.0, 2.0),
        pair(1.0e-30, 3.0e-30),
        pair(-1.0e10, 4.0e10),
        pair(f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        pair(f32::MAX, f32::MAX),
        pair(-f32::MAX, 1.0e30),
    ];

    for key in keys {
        for dist in pairs {
            assert_eq!(
                bits(&[1_000], key, dist),
                of(&definition(key, dist, 1_000)),
                "{key:?} {dist:?}"
            );
        }
    }
}

#[test]
fn the_two_stream_words_of_a_sample_use_substreams_zero_and_one() {
    // Swapping the substreams, reusing one word for both, or using the sine changes the first
    // sample of this key; the definition's sample is the one the library publishes.
    let draw = KEY.counter();
    let first = ((stream_word(KEY.seed(), draw, 0) >> 11) + 1) as f64 / TWO_POW_53;
    let angle = |retry| {
        (stream_word(KEY.seed(), draw, retry) >> 11) as f64 / TWO_POW_53 * std::f64::consts::TAU
    };
    let radius = (-2.0 * first.ln()).sqrt();
    let published = f32::from_bits(bits(&[1], KEY, UNIT)[0]);

    assert_eq!(published, (radius * angle(1).cos()) as f32);
    assert_ne!(published, (radius * angle(0).cos()) as f32);
    assert_ne!(published, (radius * angle(2).cos()) as f32);
    assert_ne!(published, (radius * angle(1).sin()) as f32);
}

#[test]
fn forced_first_word_extremes_publish_the_exact_tail_and_the_exact_centre() {
    // The stream finalizer is a bijection and `GOLDEN` is odd, so a draw whose first word is
    // chosen exactly follows from a key: found by an independent program (seed 23).
    let (smallest_draw, largest_draw) = (2_643_544_815_472_176_559u64, 5_323_950_522_679_106_251);

    assert_eq!(stream_word(23, smallest_draw, 0) >> 11, 0);
    assert_eq!(stream_word(23, largest_draw, 0) >> 11, (1 << 53) - 1);

    // `first = 2^-53`: the radius is the maximum, `sqrt(-2 ln 2^-53)`, scaled by the cosine.
    let tail = standard(23, smallest_draw);
    let angle =
        (stream_word(23, smallest_draw, 1) >> 11) as f64 / TWO_POW_53 * std::f64::consts::TAU;
    assert_eq!(tail, standard_bound() * angle.cos());
    assert!(tail.abs() <= standard_bound());
    assert_eq!(
        bits(&[1], key(23, smallest_draw), UNIT),
        vec![(tail as f32).to_bits()]
    );
    assert_eq!(bits(&[1], key(23, smallest_draw), UNIT), vec![0xc072_b465]);
    assert_eq!(
        bits(&[1], key(23, smallest_draw), pair(5.0, 3.0)),
        vec![0xc0cc_0e97]
    );

    // `first = 1`: `ln 1 = 0`, so the sample is `loc` whatever the angle.
    assert_eq!(standard(23, largest_draw).abs(), 0.0);
    assert_eq!(bits(&[1], key(23, largest_draw), UNIT), vec![0]);
    assert_eq!(
        bits(&[1], key(23, largest_draw), pair(5.0, 3.0)),
        vec![5.0f32.to_bits()]
    );
}
