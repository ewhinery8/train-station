//! The oracle against literals computed by an independent program, its own policy, and the
//! library run through the registry on the same requests (an independent cross-check: the oracle
//! never calls the core). The words are integers, so the bytes hold on every target.
pub(super) mod dtype;
pub(super) mod faults;
pub(super) mod judge_tests;
pub(super) mod seeds_tests;

use train_station::ErrorKind;

use super::RandintScenario;
use super::oracle::{RETRIES, bounded, stream_word};
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::Expected;
use crate::worker::{CandidateCall, CandidateRegistry, WorkerOutcome};

pub(super) const KEY: (u64, u64) = (23, 7);
pub(super) const LEGACY: (i64, i64) = (-7, 6);
pub(super) const FULL: (i64, i64) = (i64::MIN, i64::MAX);

pub(super) fn scenario(key: (u64, u64), range: (i64, i64), count: u64) -> RandintScenario {
    RandintScenario::new(key, range, count).unwrap()
}

/// The width `2^63 + 1` (the maximum rejection threshold) as the range `[low, low + width)`.
pub(super) fn maximum_threshold(low: i64) -> (i64, i64) {
    let high = i128::from(low) + (1i128 << 63) + 1;

    (low, i64::try_from(high).expect("representable high"))
}

/// What the library returns for the scenario's wire, run through the candidate registry.
pub(super) fn library(scenario: &RandintScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "randint",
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

pub(super) fn lanes(scenario: &RandintScenario) -> Vec<i64> {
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

/// Deterministic generator for key and range choices.
pub(super) fn generator(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11 ^ state << 7
    }
}

#[test]
fn randint_typed_oracle_matches_literal_stream_values_from_an_independent_program() {
    // Values computed once by a separate Python program from the documented stream (its own
    // finalizer, `% width`, a threshold of `2^64 % width` and unbounded integers).
    type Row = ((u64, u64), (i64, i64), Vec<i64>);
    let rows: Vec<Row> = vec![
        (KEY, LEGACY, vec![-4, -7, -7, -7, -5, -3, -6, 1]),
        (KEY, (0, 10), vec![6, 0, 1, 3, 3, 7, 5, 4]),
        (
            KEY,
            FULL,
            vec![
                0x8936_bb1e_d47a_4cce_u64 as i64,
                0x85ba_6ae3_bcd4_ed36_u64 as i64,
                0xa703_6cfb_1b02_0c9f_u64 as i64,
                0x5e53_e7e7_14cf_83f3,
            ],
        ),
        (
            KEY,
            maximum_threshold(i64::MIN),
            vec![
                -7_273_427_439_981_054_161,
                -8_497_674_256_600_226_028,
                -430_374_205_180_240_711,
                -2_426_340_794_549_959_694,
                -368_473_477_136_103_034,
                -7_998_367_556_451_630_800,
            ],
        ),
        (
            (5, 0),
            maximum_threshold(i64::MIN),
            vec![
                -1_729_500_514_384_805_196,
                -6_342_074_586_960_003_161,
                -8_553_247_020_208_786_037,
                -3_997_081_669_628_113_721,
                -4_263_995_026_347_871_832,
                -2_861_105_488_852_967_668,
            ],
        ),
        (KEY, (5, 6), vec![5, 5, 5]),
        (KEY, (-1, 1), vec![-1, -1, 0, 0, 0, 0, 0, -1]),
        (
            KEY,
            (0, 1 << 32),
            vec![3_564_784_846, 3_168_070_966, 453_119_135, 349_144_051],
        ),
        (
            (1, 2),
            (i64::MAX - 4, i64::MAX),
            vec![
                i64::MAX - 1,
                i64::MAX - 1,
                i64::MAX - 4,
                i64::MAX - 1,
                i64::MAX - 2,
                i64::MAX - 4,
                i64::MAX - 2,
                i64::MAX - 3,
            ],
        ),
    ];

    for (key, range, expected) in rows {
        let scenario = scenario(key, range, expected.len() as u64);
        assert_eq!(lanes(&scenario), expected, "{}", scenario.name());
    }
}

#[test]
fn randint_typed_oracle_publishes_the_retried_value_for_forced_retries() {
    // At width `2^63 + 1` the threshold is `2^63 - 1`, so about half the words are rejected;
    // an independent program found the draws below, where the first accepted word is the one at
    // the stated retry of the same draw (never a neighbouring counter's word).
    let range = maximum_threshold(i64::MIN);
    let threshold = (1u64 << 63) - 1;
    let width = (1u64 << 63) + 1;
    for (draw, retry, value) in [
        (0u64, 1u64, -5_957_183_380_564_808_213i64),
        (5, 3, -8_646_190_140_907_497_970),
        (120, 6, -780_321_956_942_135_133),
        (283, 8, -1_387_288_108_126_983_544),
    ] {
        for earlier in 0..retry {
            assert!(
                stream_word(0, draw, earlier) < threshold,
                "{draw} {earlier}"
            );
        }
        let word = stream_word(0, draw, retry);
        assert!(word >= threshold);
        assert_eq!(i64::MIN.wrapping_add((word % width) as i64), value);
        let single = scenario((0, draw), range, 1);
        assert_eq!(lanes(&single), [value], "draw {draw}");
        assert!(single.judge(&library(&single)));
    }
}

#[test]
fn randint_typed_bounded_accepts_from_the_threshold_and_stops_at_the_retry_budget() {
    // Powers of two have no rejected block: even word 0 is accepted.
    for width in [1u64, 2, 4, 1 << 32, 1 << 63] {
        assert_eq!(bounded(width, |_| 0), Some(0), "{width}");
    }
    // Width 3: `2^64 mod 3 = 1`, so word 0 is rejected and word 1 accepted.
    assert_eq!(bounded(3, |_| 0), None);
    assert_eq!(bounded(3, |retry| if retry == 0 { 0 } else { 4 }), Some(1));
    assert_eq!(bounded(3, |retry| if retry == 0 { 0 } else { 5 }), Some(2));
    // The retry budget is 128 attempts: acceptance at attempt 127 (the last) or none.
    let reject_until = |last: u64| move |retry: u64| if retry < last { 0 } else { 10 };
    assert_eq!(RETRIES, 128);
    assert_eq!(bounded(3, reject_until(127)), Some(1));
    assert_eq!(bounded(3, reject_until(128)), None);
    // The maximum threshold is `2^63 - 1`: that word is accepted, one below it is not.
    let width = (1u64 << 63) + 1;
    assert_eq!(bounded(width, |_| (1 << 63) - 1), Some((1 << 63) - 1));
    assert_eq!(bounded(width, |_| (1 << 63) - 2), None);
}

#[test]
fn randint_typed_policy_orders_range_layout_and_counter_refusals() {
    // The range is first, even for an empty output and an unaddressable count.
    for range in [
        (0, 0),
        (5, 5),
        (6, -7),
        (i64::MAX, i64::MIN),
        (i64::MIN, i64::MIN),
    ] {
        for count in [0u64, 1, 1000, 1 << 61, u64::MAX] {
            assert_eq!(
                scenario((1, u64::MAX), range, count).expected,
                Expected::Error(ErrorKind::Shape),
                "{range:?} {count}"
            );
        }
    }
    // Layout is next, ahead of the counter rule; I64 elements are eight bytes.
    for count in [1u64 << 61, u64::MAX / 2 + 1, u64::MAX] {
        assert_eq!(
            scenario((1, u64::MAX), LEGACY, count).expected,
            Expected::Error(ErrorKind::Layout)
        );
    }
    // The counter rule: the reserved samples must leave the next coordinate representable.
    let count = 1000u64;
    assert!(
        scenario((1, u64::MAX - count), LEGACY, count)
            .expected_error()
            .is_none()
    );
    for counter in [u64::MAX - count + 1, u64::MAX] {
        assert_eq!(
            scenario((1, counter), LEGACY, count).expected,
            Expected::Error(ErrorKind::Shape),
            "{counter}"
        );
    }
    assert_eq!(
        scenario((1, u64::MAX), LEGACY, 1).expected,
        Expected::Error(ErrorKind::Shape)
    );
    // An empty output is never refused by the counter.
    assert!(
        scenario((1, u64::MAX), LEGACY, 0)
            .expected_error()
            .is_none()
    );
    // The largest addressable count is refused by the counter without materializing it.
    for count in [(1u64 << 61) - 1, 1 << 40] {
        assert_eq!(
            scenario((1, u64::MAX - 5), LEGACY, count).expected,
            Expected::Error(ErrorKind::Shape)
        );
    }
}

#[test]
fn randint_typed_refuses_counts_it_neither_materializes_nor_classes() {
    for count in [(1 << 20) + 1, 1 << 40, (1 << 61) - 1] {
        assert_eq!(
            RandintScenario::new(KEY, LEGACY, count).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
    assert_eq!(scenario(KEY, LEGACY, 1 << 20).expected_error(), None);
}

#[test]
fn randint_typed_publishes_every_value_inside_the_range_for_every_width_class() {
    let ranges = [
        LEGACY,
        (0, 1),
        (i64::MIN, i64::MIN + 1),
        (i64::MAX - 1, i64::MAX),
        (-1, 1),
        (0, 1 << 32),
        (i64::MIN, 0),
        (0, i64::MAX),
        FULL,
        maximum_threshold(i64::MIN),
        maximum_threshold(-5),
        maximum_threshold(-1 << 62),
        (i64::MIN + 1, i64::MAX),
    ];
    for range in ranges {
        let scenario = scenario(KEY, range, 2000);
        let values = lanes(&scenario);
        assert!(
            values
                .iter()
                .all(|&value| value >= range.0 && value < range.1),
            "{range:?}"
        );
        assert!(scenario.judge(&library(&scenario)), "{range:?}");
    }
}

fn special_ranges() -> Vec<(i64, i64)> {
    let edges = [
        i64::MIN,
        i64::MIN + 1,
        -(1 << 62),
        -(1 << 32),
        -7,
        -1,
        0,
        1,
        6,
        10,
        1 << 31,
        1 << 62,
        i64::MAX - 1,
        i64::MAX,
    ];

    edges
        .iter()
        .flat_map(|&low| edges.iter().map(move |&high| (low, high)))
        .collect()
}

#[test]
fn randint_typed_oracle_agrees_with_the_library_bit_for_bit() {
    let keys = [
        KEY,
        (0, 0),
        (u64::MAX, 0),
        (1, u64::MAX - 1_000),
        (23, 4_925_890),
    ];
    let mut judged = 0;
    let mut refused = 0;
    for range in special_ranges() {
        for key in keys {
            for count in [0u64, 1, 2, 7, 100] {
                let scenario = scenario(key, range, count);
                assert!(
                    scenario.judge(&library(&scenario)),
                    "{} disagrees with the library",
                    scenario.name()
                );
                judged += 1;
                refused += usize::from(scenario.expected_error().is_some());
            }
        }
    }
    assert!(judged == 196 * 25 && refused > 0, "{judged} {refused}");

    // Counts past the parallel threshold and at the oracle's bound.
    for (key, range, count) in [
        (KEY, LEGACY, 65_537u64),
        ((9, 1 << 40), (-100, 1000), 100_003),
        (KEY, FULL, 70_001),
        ((3, 11), maximum_threshold(i64::MIN), 70_001),
        ((3, 11), (0, 3), 1 << 20),
    ] {
        let scenario = scenario(key, range, count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
    }
}

#[test]
fn randint_typed_oracle_agrees_with_the_library_on_random_requests() {
    let mut next = generator(13);
    let mut judged = 0;
    let mut values = 0;
    for _ in 0..600 {
        let (first, second) = (next() as i64, next() as i64);
        // Mix wide, narrow and inverted ranges.
        let range = match next() % 3 {
            0 => (first.min(second), first.max(second)),
            1 => (first, first.saturating_add((next() % 1000) as i64)),
            _ => (first, second),
        };
        let key = (next(), next());
        let count = next() % 40;
        let scenario = scenario(key, range, count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
        values += usize::from(scenario.expected_error().is_none());
    }
    assert!(judged == 600 && values > 200, "{values}");
}

#[test]
fn randint_typed_error_scenarios_agree_with_the_library_kinds() {
    let mut judged = 0;
    for range in [(0, 0), (5, 5), (6, -7), (i64::MAX, i64::MIN)] {
        for count in [0u64, 1, 1000, u64::MAX] {
            let scenario = scenario(KEY, range, count);
            assert_eq!(scenario.expected_error(), Some(ErrorKind::Shape));
            assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
            judged += 1;
        }
    }
    for (key, range, count, kind) in [
        (KEY, LEGACY, 1 << 61, ErrorKind::Layout),
        (KEY, LEGACY, u64::MAX, ErrorKind::Layout),
        ((1, u64::MAX), LEGACY, 1, ErrorKind::Shape),
        ((1, u64::MAX - 999), LEGACY, 1000, ErrorKind::Shape),
        ((1, u64::MAX - 5), LEGACY, 1 << 40, ErrorKind::Shape),
        ((1, u64::MAX), LEGACY, (1 << 61) - 1, ErrorKind::Shape),
    ] {
        let scenario = scenario(key, range, count);
        assert_eq!(scenario.expected_error(), Some(kind));
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
    }
    assert_eq!(judged, 22);
}

#[test]
fn randint_typed_exact_counter_limit_matches_the_library() {
    // `counter = u64::MAX - n` (so `counter + n = u64::MAX`) is the last accepted key; one more
    // is refused.
    for count in [1u64, 2, 17, 100] {
        let last = scenario((4, u64::MAX - count), LEGACY, count);
        assert_eq!(last.expected_error(), None);
        assert!(last.judge(&library(&last)));
        let over = scenario((4, u64::MAX - count + 1), LEGACY, count);
        assert_eq!(over.expected_error(), Some(ErrorKind::Shape));
        assert!(over.judge(&library(&over)));
    }
}
