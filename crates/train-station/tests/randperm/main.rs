//! `randperm` I64 core matrix on the public API. The documented definition, written here from the
//! stream words and not from the library: the output starts as `0..n`; decision `d` in `0..n - 1`
//! has `last = n - 1 - d` and `bound = last + 1`, tries the words
//! `word_r = mix(mix(seed) + (counter + d) * GOLDEN + r * SUBSTREAM)` for `r = 0, 1, ...`
//! (SplitMix64 finalizer, wrapping arithmetic), skips every word below
//! `threshold = 2^64 mod bound` (the incomplete residue block), swaps positions `last` and
//! `word_r mod bound` for the first accepted word and refuses the decision after 128 retries.
//! A permutation of `n` elements therefore reserves `n - 1` counters, one fewer than its length.
//! No libm is involved, so the bytes are platform independent. Shapes, counter limits and refusal
//! order are in `shape`, permutation-law statistics and retries in `law`, and failure recovery,
//! the serial schedule and output properties in `execution`. The exhaustion path is unreachable
//! through this API (the per-word rejection probability is at most `(n - 1) / 2^64`), so its
//! publication and recovery contract is a unit test in `ops::shared::construction_failure_tests`.
mod execution;
mod law;
mod shape;

use train_station::{GeneratorState, Tensor};

pub(crate) const KEY: GeneratorState = GeneratorState::new(23).with_counter(7);

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const SUBSTREAM: u64 = 0xd134_2543_de82_ef95;
const RETRY_BUDGET: u64 = 128;

pub(crate) fn mix(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

/// The inverse of [`mix`]: every finalizer step is a bijection, undone in reverse order.
pub(crate) fn unmix(mut word: u64) -> u64 {
    fn inverse(factor: u64) -> u64 {
        let mut inverse = factor;
        for _ in 0..6 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(factor.wrapping_mul(inverse)));
        }
        inverse
    }

    word ^= (word >> 31) ^ (word >> 62);
    word = word.wrapping_mul(inverse(0x94d0_49bb_1331_11eb));
    word ^= (word >> 27) ^ (word >> 54);
    word = word.wrapping_mul(inverse(0xbf58_476d_1ce4_e5b9));
    word ^ (word >> 30) ^ (word >> 60)
}

/// The stream word of one logical draw and substream (retry).
pub(crate) fn stream_word(seed: u64, draw: u64, retry: u64) -> u64 {
    mix(mix(seed)
        .wrapping_add(draw.wrapping_mul(GOLDEN))
        .wrapping_add(retry.wrapping_mul(SUBSTREAM)))
}

/// A seed whose word at `(draw, retry 0)` is zero: `mix(seed)` must cancel `draw * GOLDEN`.
pub(crate) fn seed_with_zero_first_word(draw: u64) -> u64 {
    unmix(0u64.wrapping_sub(draw.wrapping_mul(GOLDEN)))
}

/// The accepted swap partner of one decision and the number of words skipped before it.
/// `word_draw` is the counter coordinate whose substream supplies the words.
pub(crate) fn pick(seed: u64, word_draw: u64, bound: u64) -> (u64, u64) {
    let threshold = bound.wrapping_neg() % bound;
    for retry in 0..RETRY_BUDGET {
        let word = stream_word(seed, word_draw, retry);
        if word >= threshold {
            return (word % bound, retry);
        }
    }

    panic!("a decision exhausted its retry budget: seed {seed} draw {word_draw} bound {bound}");
}

/// Backward Fisher-Yates over `0..n` with a caller-supplied choice per `(decision, bound)`.
pub(crate) fn shuffle(count: usize, mut choose: impl FnMut(u64, u64) -> u64) -> Vec<i64> {
    let mut output: Vec<i64> = (0..count as i64).collect();
    for decision in 0..count.saturating_sub(1) {
        let last = count - 1 - decision;
        let other = choose(decision as u64, last as u64 + 1) as usize;
        output.swap(last, other);
    }

    output
}

/// The definition above for `key` and `count`.
pub(crate) fn definition(key: GeneratorState, count: usize) -> Vec<i64> {
    shuffle(count, |decision, bound| {
        pick(key.seed(), key.counter() + decision, bound).0
    })
}

/// Total rejected words over the decisions of `definition(key, count)`.
pub(crate) fn rejected_words(key: GeneratorState, count: usize) -> u64 {
    let mut total = 0;
    shuffle(count, |decision, bound| {
        let (other, retries) = pick(key.seed(), key.counter() + decision, bound);
        total += retries;
        other
    });

    total
}

pub(crate) fn values(count: usize, key: GeneratorState) -> Vec<i64> {
    Tensor::randperm(count, key)
        .unwrap()
        .to_vec::<i64>()
        .unwrap()
}

pub(crate) fn key(seed: u64, counter: u64) -> GeneratorState {
    GeneratorState::new(seed).with_counter(counter)
}

#[test]
fn the_inverse_finalizer_undoes_the_finalizer() {
    for word in [0, 1, 2, u64::MAX, GOLDEN, SUBSTREAM, 0x0123_4567_89ab_cdef] {
        assert_eq!(unmix(mix(word)), word);
        assert_eq!(mix(unmix(word)), word);
    }

    assert_eq!(stream_word(seed_with_zero_first_word(5), 5, 0), 0);
    assert_eq!(stream_word(0, 0, 0), 0);
}

#[test]
fn permutations_equal_literal_stream_values() {
    // Values computed once by an independent program from the stream definition. Seed 0 counter 0
    // starts at the zero word, so the first decision of a bound that is not a power of two retries.
    #[rustfmt::skip]
    let rows: [(u64, u64, &[i64]); 10] = [
        (23, 7, &[1, 0]),
        (23, 7, &[1, 0, 2]),
        (23, 7, &[0, 3, 4, 2, 1]),
        (23, 7, &[2, 4, 7, 5, 3, 1, 0, 6]),
        (0, 0, &[1, 0]),
        (0, 0, &[2, 1, 0]),
        (0, 0, &[4, 2, 5, 3, 6, 1, 0]),
        (0, 0, &[8, 7, 6, 5, 3, 9, 2, 4, 10, 11, 1, 0]),
        (0xdead_beef, 1 << 40, &[8, 6, 7, 0, 3, 4, 1, 2, 5]),
        (23, 7, &[10, 15, 3, 16, 8, 7, 11, 5, 0, 4, 14, 13, 2, 9, 1, 6, 12]),
    ];
    for (seed, counter, expected) in rows {
        let state = key(seed, counter);
        assert_eq!(
            values(expected.len(), state),
            expected,
            "{seed} {counter} n={}",
            expected.len()
        );
        assert_eq!(definition(state, expected.len()), expected);
    }
}

#[test]
fn permutations_follow_the_definition_for_every_key_and_size() {
    let keys = [KEY, key(0, 0), key(u64::MAX, 0), key(1, u64::MAX - 1_001)];
    for state in keys {
        for count in [2, 3, 4, 5, 7, 17, 64, 1_000] {
            let output = values(count, state);
            assert_eq!(output, definition(state, count), "{state:?} n={count}");
            let mut sorted = output;
            sorted.sort_unstable();
            assert_eq!(sorted, (0..count as i64).collect::<Vec<_>>());
        }
    }
}
