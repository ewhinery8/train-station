//! The oracle against literals computed by an independent program, its own policy, and the
//! library run through the registry on the same requests (an independent cross-check: the oracle
//! never calls the core). The words are integers, so the bytes hold on every target.
pub(super) mod dtype;
pub(super) mod faults;
pub(super) mod judge_tests;
pub(super) mod seeds_tests;

use train_station::ErrorKind;

use super::RandpermScenario;
use super::oracle::{RETRIES, bounded, permutation, stream_word};
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::Expected;
use crate::worker::{CandidateCall, CandidateRegistry, WorkerOutcome};

pub(super) const KEY: (u64, u64) = (23, 7);

pub(super) fn scenario(key: (u64, u64), count: u64) -> RandpermScenario {
    RandpermScenario::new(key, count).unwrap()
}

/// What the library returns for the scenario's wire, run through the candidate registry.
pub(super) fn library(scenario: &RandpermScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "randperm",
        version: "splitmix-substreams-v1",
        attributes: &scenario.wire().encode(),
        inputs: &[],
    });

    match result {
        Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().to_string(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

pub(super) fn lanes(scenario: &RandpermScenario) -> Vec<i64> {
    let Expected::Values { bytes, .. } = &scenario.expected else {
        panic!("{} is an error scenario", scenario.name());
    };

    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|lane| i64::from_le_bytes(*lane))
        .collect()
}

/// Deterministic generator for key and count choices.
pub(super) fn generator(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11 ^ state << 7
    }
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

/// A seed whose first word at coordinate `draw` is zero: `mix(seed)` must cancel `draw * GOLDEN`.
pub(super) fn seed_with_zero_first_word(draw: u64) -> u64 {
    unmix(0u64.wrapping_sub(draw.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
}

#[test]
fn randperm_typed_oracle_matches_literal_permutations_from_an_independent_program() {
    // Values computed once by a separate program from the documented stream (its own finalizer,
    // threshold `2^64 mod bound`, unbounded integers). Seed 0 counter 0 starts at the zero word,
    // so the first decision of a bound that is not a power of two retries.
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
        let scenario = scenario((seed, counter), expected.len() as u64);
        assert_eq!(lanes(&scenario), expected, "{}", scenario.name());
    }
}

#[test]
fn randperm_typed_oracle_retries_the_same_decision_on_the_next_substream_word() {
    // A seed solved from the bijective stream so the first word of one chosen decision is zero,
    // below the threshold of every bound that is not a power of two: the decision takes the next
    // substream word of its own coordinate, never a neighbouring decision's.
    let (count, counter) = (17u64, 3u64);
    let mut forced = 0;
    for decision in 0..count - 1 {
        let bound = count - decision;
        if bound.is_power_of_two() {
            continue;
        }
        let seed = seed_with_zero_first_word(counter + decision);
        assert_eq!(stream_word(seed, counter + decision, 0), 0);
        let honest = lanes(&scenario((seed, counter), count));
        assert_eq!(honest, permutation((seed, counter), count).unwrap());
        assert!(
            scenario((seed, counter), count).judge(&library(&scenario((seed, counter), count)))
        );

        // The shuffle with the zero word taken as is must differ whenever the accepted partner
        // is not the zero residue.
        let accepted = bounded(bound, |retry| stream_word(seed, counter + decision, retry));
        let mut unrejected: Vec<i64> = (0..count as i64).collect();
        for step in 0..count - 1 {
            let last = count - 1 - step;
            let other = if step == decision {
                0
            } else {
                bounded(last + 1, |retry| stream_word(seed, counter + step, retry)).unwrap()
            };
            unrejected.swap(last as usize, other as usize);
        }
        if accepted != Some(0) {
            assert_ne!(honest, unrejected, "decision {decision} bound {bound}");
        }
        forced += 1;
    }
    assert!(forced >= 10, "{forced}");
}

#[test]
fn randperm_typed_bounded_accepts_from_the_threshold_and_stops_at_the_retry_budget() {
    // Powers of two have no rejected block: even word 0 is accepted.
    for bound in [1u64, 2, 4, 1 << 32, 1 << 63] {
        assert_eq!(bounded(bound, |_| 0), Some(0), "{bound}");
    }
    // Bound 3: `2^64 mod 3 = 1`, so word 0 is rejected and word 1 accepted.
    assert_eq!(bounded(3, |_| 0), None);
    assert_eq!(bounded(3, |retry| if retry == 0 { 0 } else { 4 }), Some(1));
    assert_eq!(bounded(3, |retry| if retry == 0 { 0 } else { 5 }), Some(2));
    // The retry budget is 128 attempts: acceptance at attempt 127 (the last) or none.
    let reject_until = |last: u64| move |retry: u64| if retry < last { 0 } else { 10 };
    assert_eq!(RETRIES, 128);
    assert_eq!(bounded(3, reject_until(127)), Some(1));
    assert_eq!(bounded(3, reject_until(128)), None);
}

#[test]
fn randperm_typed_policy_orders_shape_layout_and_counter_refusals() {
    // A count above `i64::MAX` is Shape first, even beside an exhausted counter.
    for count in [u64::MAX, u64::MAX / 2 + 1, i64::MAX as u64 + 1] {
        for counter in [0, 7, u64::MAX] {
            assert_eq!(
                scenario((1, counter), count).expected,
                Expected::Error(ErrorKind::Shape),
                "{count} {counter}"
            );
        }
    }
    // Layout is next, ahead of the counter rule; I64 elements are eight bytes.
    for count in [1u64 << 61, 1 << 62, i64::MAX as u64] {
        for counter in [0, u64::MAX] {
            assert_eq!(
                scenario((1, counter), count).expected,
                Expected::Error(ErrorKind::Layout),
                "{count} {counter}"
            );
        }
    }
    // The counter rule reserves `n - 1` samples; `n = 0` and `n = 1` reserve none.
    for count in [2u64, 3, 17, 1000] {
        let last = u64::MAX - (count - 1);
        assert!(scenario((1, last), count).expected_error().is_none());
        for counter in [last + 1, u64::MAX] {
            assert_eq!(
                scenario((1, counter), count).expected,
                Expected::Error(ErrorKind::Shape),
                "{count} {counter}"
            );
        }
    }
    for count in [0u64, 1] {
        assert!(scenario((1, u64::MAX), count).expected_error().is_none());
    }
    // The largest addressable counts are refused by the counter without materializing them.
    for count in [(1u64 << 61) - 1, 1 << 40] {
        assert_eq!(
            scenario((1, u64::MAX - 5), count).expected,
            Expected::Error(ErrorKind::Shape)
        );
    }
}

#[test]
fn randperm_typed_refuses_counts_it_neither_materializes_nor_classes() {
    for count in [(1 << 20) + 1, 1 << 40, (1 << 61) - 1] {
        assert_eq!(
            RandpermScenario::new(KEY, count).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
    assert_eq!(scenario(KEY, 1 << 20).expected_error(), None);
}

#[test]
fn randperm_typed_outputs_are_bijections_of_the_count() {
    for (key, count) in [
        (KEY, 0u64),
        (KEY, 1),
        (KEY, 2),
        (KEY, 9),
        ((0, 0), 1000),
        ((5, 9), 4097),
    ] {
        let mut sorted = lanes(&scenario(key, count));
        sorted.sort_unstable();
        assert!(
            sorted
                .iter()
                .enumerate()
                .all(|(index, &value)| value == index as i64),
            "{key:?} {count}"
        );
    }
}

#[test]
fn randperm_typed_oracle_agrees_with_the_library_bit_for_bit() {
    let keys = [
        KEY,
        (0, 0),
        (u64::MAX, 0),
        (1, u64::MAX - 1_000),
        (23, 4_925_890),
        (1, u64::MAX),
    ];
    let mut judged = 0;
    let mut refused = 0;
    for key in keys {
        for count in [0u64, 1, 2, 3, 4, 7, 17, 64, 100, 999, 1000, 1001] {
            let scenario = scenario(key, count);
            assert!(
                scenario.judge(&library(&scenario)),
                "{} disagrees with the library",
                scenario.name()
            );
            judged += 1;
            refused += usize::from(scenario.expected_error().is_some());
        }
    }
    assert!(judged == 72 && refused > 0, "{judged} {refused}");

    // Counts past the parallel threshold of the other constructors and at the oracle's bound.
    for (key, count) in [
        (KEY, 65_537u64),
        ((9, 1 << 40), 100_003),
        ((3, 11), 1 << 20),
    ] {
        let scenario = scenario(key, count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
    }
}

#[test]
fn randperm_typed_oracle_agrees_with_the_library_on_random_requests() {
    let mut next = generator(13);
    let mut values = 0;
    for _ in 0..600 {
        // Mix small and near-exhausted counters; counts stay small.
        let counter = match next() % 3 {
            0 => next(),
            1 => u64::MAX - next() % 60,
            _ => next() % 1000,
        };
        let scenario = scenario((next(), counter), next() % 40);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        values += usize::from(scenario.expected_error().is_none());
    }
    assert!(values > 200, "{values}");
}

#[test]
fn randperm_typed_error_scenarios_agree_with_the_library_kinds() {
    let mut judged = 0;
    for (key, count, kind) in [
        (KEY, u64::MAX, ErrorKind::Shape),
        (KEY, i64::MAX as u64 + 1, ErrorKind::Shape),
        (KEY, 1 << 61, ErrorKind::Layout),
        (KEY, i64::MAX as u64, ErrorKind::Layout),
        ((1, u64::MAX), 2, ErrorKind::Shape),
        ((1, u64::MAX - 998), 1000, ErrorKind::Shape),
        ((1, u64::MAX - 5), 1 << 40, ErrorKind::Shape),
        ((1, u64::MAX), (1 << 61) - 1, ErrorKind::Shape),
    ] {
        let scenario = scenario(key, count);
        assert_eq!(scenario.expected_error(), Some(kind));
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
    }
    assert_eq!(judged, 8);
    // The exact limit: `counter = u64::MAX - (n - 1)` is accepted, one more is refused.
    for count in [2u64, 3, 17, 100] {
        let last = scenario((4, u64::MAX - (count - 1)), count);
        assert_eq!(last.expected_error(), None);
        assert!(last.judge(&library(&last)));
        let over = scenario((4, u64::MAX - (count - 1) + 1), count);
        assert_eq!(over.expected_error(), Some(ErrorKind::Shape));
        assert!(over.judge(&library(&over)));
    }
}
