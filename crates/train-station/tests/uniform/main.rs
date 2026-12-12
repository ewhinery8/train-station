//! `uniform` F32 core matrix on the public API. The documented definition, written here from the
//! stream words and not from the library: sample `i` of key `(seed, counter)` draws
//! `word = mix(mix(seed) + (counter + i) * GOLDEN)` (SplitMix64 finalizer, wrapping arithmetic),
//! `unit = (word >> 40) / 2^24`, `value = f32(f64(loc) + f64(scale) * unit)` with one rounding,
//! and a value whose distance from `loc` reaches `scale` is replaced by its next lower F32 (never
//! below `loc`) so the upper endpoint is never published. Zero scale publishes `loc` bit for bit.
//! Shapes, counter limits and refusal order are in `shape`, the parameter domains and tiny and
//! overflowing intervals in `parameters`, failure recovery, worker teams and output properties in
//! `execution`.
mod execution;
mod parameters;
mod shape;

use train_station::{Distribution, GeneratorState, Tensor};

pub(crate) const KEY: GeneratorState = GeneratorState::new(23).with_counter(7);
pub(crate) const UNIT: Distribution = Distribution::uniform(0.0, 1.0);

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

fn mix(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

/// The stream word of one logical draw.
pub(crate) fn stream_word(seed: u64, draw: u64) -> u64 {
    mix(mix(seed).wrapping_add(draw.wrapping_mul(GOLDEN)))
}

/// The definition above for the first `count` samples of `key`.
pub(crate) fn definition(key: GeneratorState, dist: Distribution, count: usize) -> Vec<f32> {
    (0..count as u64)
        .map(|index| {
            if dist.scale() == 0.0 {
                return dist.loc() as f32;
            }

            let unit = (stream_word(key.seed(), key.counter() + index) >> 40) as f64 / 16_777_216.0;
            let value = (dist.loc() + dist.scale() * unit) as f32;

            // A rounded value that reaches the width is the excluded endpoint.
            if f64::from(value) - dist.loc() >= dist.scale() {
                return value.next_down().max(dist.loc() as f32);
            }

            value
        })
        .collect()
}

/// Builds the tensor and returns its F32 bit patterns.
pub(crate) fn bits(shape: &[usize], key: GeneratorState, dist: Distribution) -> Vec<u32> {
    Tensor::uniform(shape, key, dist)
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

fn key(seed: u64, counter: u64) -> GeneratorState {
    GeneratorState::new(seed).with_counter(counter)
}

fn interval(loc: f32, scale: f32) -> Distribution {
    Distribution::new(f64::from(loc), f64::from(scale))
}

#[test]
fn first_samples_equal_literal_stream_values() {
    // Words and values computed once by an independent program from the stream definition.
    // Seed 0 counter 0 starts at the zero word, so the first sample is `loc` itself.
    assert_eq!(
        bits(&[4], key(0, 0), UNIT),
        vec![0x0000_0000, 0x3f62_20a8, 0x3edc_f13c, 0x3cd8_8ba0]
    );
    assert_eq!(
        bits(&[4], KEY, UNIT),
        vec![0x3d13_6bb0, 0x3cb7_4d40, 0x3e1c_0db0, 0x3f5e_53e7]
    );
    assert_eq!(
        bits(&[4], KEY, interval(-1.0, 2.0)),
        vec![0xbf6d_928a, 0xbf74_8b2c, 0xbf31_f928, 0x3f3c_a7ce]
    );
    assert_eq!(
        bits(&[4], key(0xdead_beef, 1 << 40), interval(3.0, 0.5)),
        vec![0x4044_1fd1, 0x4055_3633, 0x404f_5071, 0x4040_0ae5]
    );
}

#[test]
fn samples_follow_the_definition_for_every_key_and_interval() {
    let keys = [KEY, key(0, 0), key(u64::MAX, 0), key(1, u64::MAX - 1_000)];
    let intervals = [
        UNIT,
        interval(-1.0, 2.0),
        interval(1.0e-30, 3.0e-30),
        interval(-1.0e10, 4.0e10),
        interval(f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        interval(-f32::MAX, f32::MAX),
    ];

    for key in keys {
        for dist in intervals {
            assert_eq!(
                bits(&[1_000], key, dist),
                of(&definition(key, dist, 1_000)),
                "{key:?} {dist:?}"
            );
        }
    }
}

#[test]
fn forced_word_extremes_publish_the_exact_interval_ends() {
    // Found by searching seed 23: the first draws whose top 24 word bits are all zero and all one.
    let (zero_draw, ones_draw) = (4_925_896, 5_200_552);
    assert_eq!(stream_word(23, zero_draw) >> 40, 0);
    assert_eq!(stream_word(23, ones_draw) >> 40, 0xff_ffff);

    // Unit zero publishes `loc`; the largest unit is one 24-bit step below the width.
    assert_eq!(
        bits(&[1], key(23, zero_draw), interval(-2.5, 4.0)),
        vec![(-2.5f32).to_bits()]
    );
    assert_eq!(
        bits(&[1], key(23, ones_draw), UNIT),
        vec![(1.0 - 2.0f32.powi(-24)).to_bits()]
    );

    // At 1.0 the sum `2 - 2^-24` is a tie that rounds to even, to the excluded 2.0, so the
    // upper endpoint must be repaired to the next lower F32.
    let repaired = bits(&[1], key(23, ones_draw), interval(1.0, 1.0));
    assert_eq!(repaired, vec![0x3fff_ffff]);
    assert!(f32::from_bits(repaired[0]) < 2.0);
}
