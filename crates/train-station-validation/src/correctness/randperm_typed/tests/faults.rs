//! Exact judge fault sensitivity, wire and name identity, and the unchanged legacy request.
use train_station::ErrorKind;

use super::super::oracle::{bounded, stream_word};
use super::super::{RandpermScenario, SCENARIO_PREFIX};
use crate::ValidationErrorKind;
use crate::contract::ConstructionWords;
use crate::correctness::randperm_typed::tests::{
    KEY, lanes, library, scenario, seed_with_zero_first_word,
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

/// A backward Fisher-Yates built by hand from the documented words with one deliberate fault:
/// `choose(decision, last)` returns the swap partner of the position `last`.
fn shuffled(
    (seed, counter): (u64, u64),
    count: u64,
    choose: &dyn Fn(u64, u64, u64) -> u64,
) -> Vec<i64> {
    let mut output: Vec<i64> = (0..count as i64).collect();
    for decision in 0..count.saturating_sub(1) {
        let last = count - 1 - decision;
        output.swap(
            last as usize,
            choose(seed, counter + decision, last) as usize,
        );
    }

    output
}

fn honest_partner(seed: u64, draw: u64, last: u64) -> u64 {
    bounded(last + 1, |retry| stream_word(seed, draw, retry)).unwrap()
}

#[test]
fn randperm_typed_judge_rejects_value_order_and_shape_faults() {
    let scenario = scenario(KEY, 40);
    let honest = lanes(&scenario);
    assert!(scenario.judge(&values(40, &honest)));
    assert!(scenario.judge(&library(&scenario)));
    assert_eq!(
        shuffled(KEY, 40, &honest_partner),
        honest,
        "own construction from the documented words"
    );

    for index in 0..40 {
        let mut wrong = honest.clone();
        wrong[index] += 1;
        assert!(!scenario.judge(&values(40, &wrong)), "lane {index}");
    }

    let mut duplicate = honest.clone();
    duplicate[0] = duplicate[1];
    assert!(
        !scenario.judge(&values(40, &duplicate)),
        "a duplicate value"
    );

    let mut swapped = honest.clone();
    swapped.swap(0, 1);
    assert!(!scenario.judge(&values(40, &swapped)), "two lanes swapped");

    let mut reversed = honest.clone();
    reversed.reverse();
    assert!(!scenario.judge(&values(40, &reversed)), "reversed");

    let identity: Vec<i64> = (0..40).collect();
    assert!(!scenario.judge(&values(40, &identity)), "identity");
    assert!(!scenario.judge(&values(39, &honest[..39])), "dropped lane");
    assert!(!scenario.judge(&values(40, &honest[..39])), "short bytes");

    let narrow = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![40],
        honest
            .iter()
            .flat_map(|&lane| (lane as i32).to_le_bytes())
            .collect(),
    )]);
    assert!(!scenario.judge(&narrow), "I32 bytes");

    let rank_two = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![5, 8],
        honest.iter().flat_map(|lane| lane.to_le_bytes()).collect(),
    )]);
    assert!(!scenario.judge(&rank_two), "rank two");
}

#[test]
fn randperm_typed_judge_rejects_algorithm_and_key_mutants() {
    let (count, scenario) = (64u64, scenario(KEY, 64));
    let honest = lanes(&scenario);
    // A modulo without rejection differs only at forced words (probability about n / 2^64 per
    // decision), so it is pinned by the forced-word test below instead.
    let mutants: [(&str, Vec<i64>); 5] = [
        // Sattolo: the partner is drawn below `last`, never `last` itself.
        (
            "sattolo",
            shuffled(KEY, count, &|seed, draw, last| {
                if last == 0 {
                    0
                } else {
                    bounded(last, |retry| stream_word(seed, draw, retry)).unwrap()
                }
            }),
        ),
        // The word index of the decision taken from the position instead of the decision.
        (
            "position word",
            shuffled(KEY, count, &|seed, _draw, last| {
                honest_partner(seed, KEY.1 + last, last)
            }),
        ),
        // The next decision's word.
        (
            "next word",
            shuffled(KEY, count, &|seed, draw, last| {
                honest_partner(seed, draw + 1, last)
            }),
        ),
        // The retry substream index shifted by one.
        (
            "retries from one",
            shuffled(KEY, count, &|seed, draw, last| {
                bounded(last + 1, |retry| stream_word(seed, draw, retry + 1)).unwrap()
            }),
        ),
        // The seed and counter swapped.
        (
            "swapped key",
            shuffled((KEY.1, KEY.0), count, &honest_partner),
        ),
    ];

    for (name, mutant) in mutants {
        assert_ne!(mutant, honest, "{name}");
        assert!(!scenario.judge(&values(count, &mutant)), "{name}");
    }

    // A forward shuffle (position `d` swapped with a partner in `[d, n)`) is another stream.
    let forward: Vec<i64> = {
        let mut output: Vec<i64> = (0..count as i64).collect();
        for decision in 0..count - 1 {
            let bound = count - decision;
            let other =
                decision + bounded(bound, |retry| stream_word(23, 7 + decision, retry)).unwrap();
            output.swap(decision as usize, other as usize);
        }
        output
    };

    assert!(!scenario.judge(&values(count, &forward)), "forward");

    // Each decision is one coordinate: a count of `n` decisions would reuse the counter limit.
    assert!(scenario.judge(&values(count, &shuffled(KEY, count, &honest_partner))));
}

#[test]
fn randperm_typed_judge_rejects_a_zero_word_taken_without_rejection() {
    // A word of zero is below the threshold of every bound that is not a power of two, and the
    // plain residue of that word differs from the accepted retry only at forced words, so the
    // forced seed of one decision of a 17-element shuffle exposes the missing rejection.
    let (count, counter, decision) = (17u64, 3u64, 4u64);
    let seed = seed_with_zero_first_word(counter + decision);
    let honest = scenario((seed, counter), count);
    assert!(honest.judge(&library(&honest)));

    let plain = shuffled((seed, counter), count, &|seed, draw, last| {
        if draw == counter + decision {
            stream_word(seed, draw, 0) % (last + 1)
        } else {
            honest_partner(seed, draw, last)
        }
    });

    assert_ne!(plain, lanes(&honest));
    assert!(!honest.judge(&values(count, &plain)));
}

#[test]
fn randperm_typed_judge_rejects_wrong_error_kind_atomicity_and_values_for_an_error() {
    let refused = scenario(KEY, u64::MAX);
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
    assert!(!refused.judge(&values(2, &[1, 0])));
    assert!(refused.judge(&library(&refused)));

    let layout = scenario(KEY, 1 << 61);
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
    let accepted = scenario(KEY, 2);
    assert!(!accepted.judge(&failure(
        ErrorKind::Shape,
        true,
        ValidationErrorKind::Operation
    )));
}

#[test]
fn randperm_typed_wire_is_the_unchanged_48_byte_request() {
    for count in [0u64, 1, 3, 17, 65_537] {
        let legacy = crate::correctness::construction::request("randperm", count, 1);
        let typed = scenario(KEY, count);
        assert_eq!(typed.wire().encode(), legacy.attributes());
        assert_eq!(typed.wire().encode().len(), 48);
        assert_eq!(
            RandpermScenario::decode(legacy.attributes()).unwrap(),
            typed
        );
    }

    let request = scenario((0x1234, 0x5678), 9).case_request("case").unwrap();
    assert_eq!(request.attributes().len(), 48);
    assert_eq!(
        ConstructionWords::decode(request.attributes()).unwrap().0,
        [9, 0x1234, 0x5678, 0, 0, 0]
    );
}

#[test]
fn randperm_typed_decode_refuses_foreign_wires() {
    let good = scenario(KEY, 3).wire();
    assert!(RandpermScenario::decode(&good.encode()).is_ok());

    // The fourth and fifth words must be zero. The sixth must hold a valid dtype code.
    for (word, value) in [(3, 1), (4, 1), (5, u64::MAX)] {
        let mut words = good.0;
        words[word] = value;
        assert_eq!(
            RandpermScenario::decode(&ConstructionWords(words).encode())
                .unwrap_err()
                .kind(),
            ValidationErrorKind::Setup,
            "word {word}"
        );
    }

    let mut short = good.encode();
    short.pop();
    assert!(RandpermScenario::decode(&short).is_err());

    // Every count word is a request: counts above `i64::MAX` decode as refused scenarios.
    let wide = ConstructionWords([u64::MAX, 23, 7, 0, 0, 0]);
    assert_eq!(
        RandpermScenario::decode(&wide.encode())
            .unwrap()
            .expected_error(),
        Some(ErrorKind::Shape)
    );
}

#[test]
fn randperm_typed_names_carry_key_count_and_outcome() {
    assert_eq!(scenario(KEY, 3).name(), "randperm_typed_s17_c7_n3_values");
    assert_eq!(
        scenario((1, u64::MAX), 2).name(),
        "randperm_typed_s1_cffffffffffffffff_n2_errorshape"
    );
    assert_eq!(
        scenario(KEY, 1 << 61).name(),
        "randperm_typed_s17_c7_n2305843009213693952_errorlayout"
    );

    let mut names = std::collections::HashSet::new();
    for key in [(0, 0), (0, 1), (1, 0), (1, u64::MAX)] {
        for count in [0u64, 1, 2, 3, u64::MAX] {
            let name = scenario(key, count).name();
            assert!(name.starts_with(SCENARIO_PREFIX));
            assert!(!name.starts_with("construction_"));
            assert!(names.insert(name));
        }
    }

    assert_eq!(names.len(), 20);
}
