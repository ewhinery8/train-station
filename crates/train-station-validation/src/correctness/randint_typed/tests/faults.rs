//! Exact judge fault sensitivity, wire and name identity, and the unchanged legacy request.
use train_station::ErrorKind;

use super::super::oracle::stream_word;
use super::super::{RandintScenario, SCENARIO_PREFIX};
use crate::ValidationErrorKind;
use crate::contract::ConstructionWords;
use crate::correctness::randint_typed::tests::{
    FULL, KEY, LEGACY, lanes, library, maximum_threshold, scenario,
};
use crate::worker::{EncodedTensor, WorkerOutcome};

pub(in super::super) fn values(count: u64, lanes: &[i64]) -> WorkerOutcome {
    WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![count],
        lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect(),
    )])
}

fn failure(kind: ErrorKind, atomic: bool, outer: ValidationErrorKind) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: outer,
        message: String::new(),
        operation_kind: Some(kind),
        mutation_atomic: atomic,
    }
}

/// A sampler built by hand from the documented words with one deliberate fault; `offset`
/// decides, per key, draw and width, how the word becomes an offset.
fn faulty(
    (seed, counter): (u64, u64),
    (range, count): ((i64, i64), u64),
    offset: &dyn Fn(u64, u64, u64) -> u64,
) -> Vec<i64> {
    let width = (i128::from(range.1) - i128::from(range.0)) as u64;

    (0..count)
        .map(|index| {
            (i128::from(range.0) + i128::from(offset(seed, counter + index, width))) as i64
        })
        .collect()
}

fn inverse_multiplier(odd: u64) -> u64 {
    let mut inverse = odd;
    for _ in 0..6 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
    }

    inverse
}

/// The inverse of SplitMix64's finalizer.
fn unmix(mut word: u64) -> u64 {
    word ^= (word >> 31) ^ (word >> 62);
    word = word.wrapping_mul(inverse_multiplier(0x94d0_49bb_1331_11eb));
    word ^= (word >> 27) ^ (word >> 54);
    word = word.wrapping_mul(inverse_multiplier(0xbf58_476d_1ce4_e5b9));
    word ^ (word >> 30) ^ (word >> 60)
}

/// The counter whose first word (substream 0) under `seed` is exactly `word`.
fn draw_with_first_word(seed: u64, word: u64) -> u64 {
    let target = unmix(word).wrapping_sub(unmix_free_mix(seed));

    target.wrapping_mul(inverse_multiplier(0x9e37_79b9_7f4a_7c15))
}

/// `mix(seed)` as the stream applies it, through the oracle's own word at draw zero minus its
/// draw term: the stream word at draw 0 is `mix(mix(seed))`, so `mix(seed)` is its pre-image.
fn unmix_free_mix(seed: u64) -> u64 {
    unmix(stream_word(seed, 0, 0))
}

/// The honest definition rebuilt from the words: the first word at or above `2^64 mod width`.
fn honest_offset(seed: u64, draw: u64, width: u64) -> u64 {
    let threshold = ((1u128 << 64) % u128::from(width)) as u64;
    let word = (0..128)
        .map(|retry| stream_word(seed, draw, retry))
        .find(|&word| word >= threshold)
        .expect("a retry is accepted");

    word % width
}

#[test]
fn randint_typed_judge_rejects_one_value_swapped_counter_and_shape_faults() {
    let scenario = scenario(KEY, (-1000, 1000), 9);
    let honest = lanes(&scenario);
    assert!(scenario.judge(&values(9, &honest)));
    assert!(scenario.judge(&library(&scenario)));
    assert_eq!(
        faulty(KEY, ((-1000, 1000), 9), &honest_offset),
        honest,
        "own construction from the documented words"
    );

    for index in 0..9 {
        for delta in [1i64, -1] {
            let mut wrong = honest.clone();
            wrong[index] += delta;
            assert!(!scenario.judge(&values(9, &wrong)), "lane {index}");
        }
    }

    let mut swapped = honest.clone();
    swapped.swap(0, 1);
    assert!(!scenario.judge(&values(9, &swapped)));

    // The stream shifted by one counter is a different sequence.
    let shifted = lanes(&crate::correctness::randint_typed::tests::scenario(
        (23, 8),
        (-1000, 1000),
        9,
    ));
    assert!(!scenario.judge(&values(9, &shifted)), "swapped counter");
    assert!(shifted[..8] == honest[1..], "shifted by one draw");
    assert!(!scenario.judge(&values(8, &honest[..8])), "dropped lane");
    assert!(!scenario.judge(&values(9, &honest[..8])), "short bytes");

    let narrow = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![9],
        honest
            .iter()
            .flat_map(|&lane| (lane as i32).to_le_bytes())
            .collect(),
    )]);
    assert!(!scenario.judge(&narrow), "I32 bytes");
    let rank_two = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![3, 3],
        honest.iter().flat_map(|lane| lane.to_le_bytes()).collect(),
    )]);
    assert!(!scenario.judge(&rank_two), "rank two");
}

#[test]
fn randint_typed_judge_rejects_modulo_without_rejection_and_a_wrong_threshold() {
    // Width `2^63 + 1`: a plain modulo of the first word (no rejection) differs wherever the
    // honest definition rejects, about half the draws.
    let range = maximum_threshold(i64::MIN);
    let honest = scenario(KEY, range, 400);
    let honest_lanes = lanes(&honest);
    assert!(honest.judge(&library(&honest)));

    let plain = faulty(KEY, (range, 400), &|seed, draw, width| {
        stream_word(seed, draw, 0) % width
    });

    let misses = plain
        .iter()
        .zip(&honest_lanes)
        .filter(|(ours, honest)| ours != honest)
        .count();
    assert!(misses > 100, "{misses}");

    assert!(
        !honest.judge(&values(400, &plain)),
        "modulo without rejection"
    );

    // A threshold one too high or one too low differs from the definition only for the single
    // word equal to `threshold` or `threshold - 1` (probability 2^-64 per word), so those words
    // are forced: `mix` is a bijection, and the draws below carry them as their first word.

    let threshold = (1u64 << 63) - 1;
    for (adjust, forced) in [(1i128, threshold), (-1, threshold - 1)] {
        let draw = draw_with_first_word(0, forced);
        assert_eq!(stream_word(0, draw, 0), forced);
        let honest = scenario((0, draw), range, 1);
        assert!(honest.judge(&library(&honest)));
        let wrong = faulty((0, draw), (range, 1), &|seed, draw, width| {
            let threshold = (((1u128 << 64) % u128::from(width)) as i128 + adjust) as u64;
            let word = (0..128)
                .map(|retry| stream_word(seed, draw, retry))
                .find(|&word| word >= threshold)
                .unwrap();

            word % width
        });
        assert_ne!(wrong, lanes(&honest), "threshold {adjust:+}");
        assert!(!honest.judge(&values(1, &wrong)), "threshold {adjust:+}");
    }

    // A power-of-two width has no rejected block, so the plain modulo is exact there.
    let narrow = scenario(KEY, (0, 1 << 20), 400);
    let plain = faulty(KEY, ((0, 1 << 20), 400), &|seed, draw, width| {
        stream_word(seed, draw, 0) % width
    });
    assert!(narrow.judge(&values(400, &plain)));
}

#[test]
fn randint_typed_judge_rejects_swapped_retry_and_counter_streams() {
    let range = maximum_threshold(i64::MIN);
    let honest = scenario((0, 0), range, 200);
    let honest_lanes = lanes(&honest);
    assert!(honest.judge(&library(&honest)));

    // A rejected word replaced by the neighbouring draw's word instead of the next retry.
    let neighbour = faulty((0, 0), (range, 200), &|seed, draw, width| {
        let threshold = ((1u128 << 64) % u128::from(width)) as u64;
        let word = (0..128)
            .map(|step| stream_word(seed, draw + step, 0))
            .find(|&word| word >= threshold)
            .unwrap();

        word % width
    });
    assert!(neighbour != honest_lanes);
    assert!(!honest.judge(&values(200, &neighbour)), "neighbour counter");

    // Retries indexed from one instead of zero.
    let skipped = faulty((0, 0), (range, 200), &|seed, draw, width| {
        let threshold = ((1u128 << 64) % u128::from(width)) as u64;
        let word = (1..129)
            .map(|retry| stream_word(seed, draw, retry))
            .find(|&word| word >= threshold)
            .unwrap();

        word % width
    });
    assert!(!honest.judge(&values(200, &skipped)), "retries from one");
}

#[test]
fn randint_typed_judge_rejects_an_i64_base_addition_and_an_inclusive_high() {
    // Offsets above `i64::MAX` exist only for a wide range; an offset narrowed to i64 before the
    // addition (or a saturating one) loses them.
    let range = FULL;
    let honest = scenario(KEY, range, 64);
    let honest_lanes = lanes(&honest);
    assert!(honest.judge(&library(&honest)));

    let clamped = faulty(KEY, (range, 64), &|seed, draw, width| {
        honest_offset(seed, draw, width).min(i64::MAX as u64)
    });
    assert!(clamped != honest_lanes);
    assert!(!honest.judge(&values(64, &clamped)), "clamped offset");

    // Half the offsets of a full-width range are above `i64::MAX`.
    assert!(
        honest_lanes.iter().any(|&value| value >= 0) && honest_lanes.iter().any(|&value| value < 0)
    );

    // An inclusive `high` is a different width (`width + 1`) and so a different stream.
    let inclusive = lanes(&scenario(KEY, (-7, 7), 200));
    let exclusive = scenario(KEY, LEGACY, 200);
    assert!(!exclusive.judge(&values(200, &inclusive)));
    let widened = faulty(KEY, (LEGACY, 200), &|seed, draw, width| {
        honest_offset(seed, draw, width + 1)
    });
    assert!(!exclusive.judge(&values(200, &widened)), "inclusive high");
    assert!(widened.contains(&6), "reaches high");

    // Shifting the base by one is a different range.
    let other = lanes(&scenario(KEY, (-6, 7), 200));
    assert!(!exclusive.judge(&values(200, &other)), "shifted range");
}

#[test]
fn randint_typed_judge_rejects_wrong_error_kind_atomicity_and_values_for_an_error() {
    let refused = scenario(KEY, (5, 5), 4);
    assert_eq!(refused.expected_error(), Some(ErrorKind::Shape));
    assert!(refused.judge(&failure(
        ErrorKind::Shape,
        true,
        ValidationErrorKind::Operation
    )));
    assert!(!refused.judge(&failure(
        ErrorKind::Layout,
        true,
        ValidationErrorKind::Operation
    )));
    assert!(!refused.judge(&failure(
        ErrorKind::Execution,
        true,
        ValidationErrorKind::Operation
    )));
    assert!(!refused.judge(&failure(
        ErrorKind::Shape,
        false,
        ValidationErrorKind::Operation
    )));
    assert!(!refused.judge(&failure(ErrorKind::Shape, true, ValidationErrorKind::Setup)));
    assert!(!refused.judge(&values(4, &[0, 0, 0, 0])));
    assert!(refused.judge(&library(&refused)));

    let layout = scenario(KEY, LEGACY, u64::MAX);
    assert!(layout.judge(&failure(
        ErrorKind::Layout,
        true,
        ValidationErrorKind::Operation
    )));
    assert!(!layout.judge(&failure(
        ErrorKind::Shape,
        true,
        ValidationErrorKind::Operation
    )));

    // An accepted request is not satisfied by a refusal.
    let accepted = scenario(KEY, LEGACY, 2);
    assert!(!accepted.judge(&failure(
        ErrorKind::Shape,
        true,
        ValidationErrorKind::Operation
    )));
}

#[test]
fn randint_typed_wire_is_the_unchanged_48_byte_request() {
    for count in [0u64, 1, 3, 17, 65_537] {
        let legacy = crate::correctness::construction::request("randint", count, 1);
        let typed = scenario(KEY, LEGACY, count);
        assert_eq!(typed.wire().encode(), legacy.attributes());
        assert_eq!(typed.wire().encode().len(), 48);
        assert_eq!(RandintScenario::decode(legacy.attributes()).unwrap(), typed);
    }

    let request = scenario((0x1234, 0x5678), (i64::MIN, -3), 9)
        .case_request("case")
        .unwrap();
    assert_eq!(request.attributes().len(), 48);
    assert_eq!(
        ConstructionWords::decode(request.attributes()).unwrap().0,
        [9, 0x1234, 0x5678, 1 << 63, (-3i64) as u64, 0]
    );
}

#[test]
fn randint_typed_decode_refuses_foreign_wires() {
    let good = scenario(KEY, LEGACY, 3).wire();
    assert!(RandintScenario::decode(&good.encode()).is_ok());
    let bad = ConstructionWords([3, 23, 7, (-7i64) as u64, 6, u64::MAX]);
    assert_eq!(
        RandintScenario::decode(&bad.encode()).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );

    let mut short = good.encode();
    short.pop();
    assert!(RandintScenario::decode(&short).is_err());
    // Every 64-bit pattern is a valid endpoint: no word is refused for its width.
    let wide = ConstructionWords([3, 23, 7, u64::MAX, 0, 0]);
    assert_eq!(
        RandintScenario::decode(&wide.encode()).unwrap(),
        scenario(KEY, (-1, 0), 3)
    );
}

#[test]
fn randint_typed_names_carry_range_key_count_and_outcome() {
    assert_eq!(
        scenario(KEY, LEGACY, 3).name(),
        "randint_typed_fffffffffffffff9_0000000000000006_s17_c7_n3_values"
    );
    assert_eq!(
        scenario((1, u64::MAX), (3, 3), 0).name(),
        "randint_typed_0000000000000003_0000000000000003_s1_cffffffffffffffff_n0_errorshape"
    );
    assert_eq!(
        scenario(KEY, LEGACY, u64::MAX).name(),
        "randint_typed_fffffffffffffff9_0000000000000006_s17_c7_n18446744073709551615_errorlayout"
    );

    let mut names = std::collections::HashSet::new();
    for range in [
        (0, 1),
        (1, 2),
        (i64::MIN, i64::MAX),
        (i64::MIN + 1, i64::MAX),
        (i64::MIN, i64::MAX - 1),
    ] {
        for key in [(0, 0), (0, 1), (1, 0)] {
            for count in [0u64, 1] {
                let name = scenario(key, range, count).name();
                assert!(name.starts_with(SCENARIO_PREFIX));
                assert!(!name.starts_with("construction_"));
                assert!(names.insert(name));
            }
        }
    }

    assert_eq!(names.len(), 30);
}
