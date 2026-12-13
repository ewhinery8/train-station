//! Exact judge fault sensitivity, wire and name identity, and the unchanged legacy request.
use train_station::ErrorKind;

use super::super::{SCENARIO_PREFIX, UniformScenario};
use crate::ValidationErrorKind;
use crate::contract::ConstructionWords;
use crate::correctness::uniform_typed::tests::{
    KEY, MAX, NEGATIVE_ZERO, ONE, TWO, UNIT, generator, lanes, library, scenario,
};
use crate::worker::{EncodedTensor, WorkerOutcome};

pub(in super::super) fn values(count: u64, lanes: &[u32]) -> WorkerOutcome {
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

#[test]
fn uniform_typed_judge_rejects_one_ulp_swapped_counter_and_shape_faults() {
    let scenario = scenario(KEY, (0xc020_0000, 0x4080_0000), 9);
    let honest = lanes(&scenario);
    assert!(scenario.judge(&values(9, &honest)));
    assert!(scenario.judge(&library(&scenario)));

    for index in 0..9 {
        for delta in [1u32, u32::MAX] {
            let mut faulty = honest.clone();
            faulty[index] = faulty[index].wrapping_add(delta);
            assert!(!scenario.judge(&values(9, &faulty)), "lane {index}");
        }
    }
    let mut swapped = honest.clone();
    swapped.swap(0, 1);
    assert!(!scenario.judge(&values(9, &swapped)));
    // The stream shifted by one counter is a different sequence.
    let shifted = lanes(&crate::correctness::uniform_typed::tests::scenario(
        (23, 8),
        (0xc020_0000, 0x4080_0000),
        9,
    ));
    assert!(!scenario.judge(&values(9, &shifted)), "swapped counter");
    assert!(shifted[..8] == honest[1..], "shifted by one draw");
    assert!(!scenario.judge(&values(8, &honest[..8])), "dropped lane");
    assert!(!scenario.judge(&values(9, &honest[..8])), "short bytes");
    let wide = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![9],
        honest
            .iter()
            .flat_map(|&lane| f64::from(f32::from_bits(lane)).to_le_bytes())
            .collect(),
    )]);
    assert!(!scenario.judge(&wide), "F64 bytes");
    let rank_two = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![3, 3],
        honest.iter().flat_map(|lane| lane.to_le_bytes()).collect(),
    )]);
    assert!(!scenario.judge(&rank_two), "rank two");

    // A zero scale yields `loc` with its zero sign.
    let zero = crate::correctness::uniform_typed::tests::scenario(KEY, (NEGATIVE_ZERO, 0), 2);
    assert!(zero.judge(&values(2, &[NEGATIVE_ZERO; 2])));
    assert!(!zero.judge(&values(2, &[0, 0])), "zero sign lost");
}

#[test]
fn uniform_typed_judge_rejects_a_published_upper_endpoint_and_a_unit_interval_fault() {
    // Draw 5,200,552 of seed 23 is the largest unit; the tie at width 1 rounds up to the excluded
    // endpoint 2.0, which the oracle repairs to 0x3fffffff.
    let tie = scenario((23, 5_200_552), (ONE, ONE), 1);
    assert!(tie.judge(&values(1, &[0x3fff_ffff])));
    assert!(!tie.judge(&values(1, &[TWO])), "published endpoint");
    assert!(tie.judge(&library(&tie)));

    // The unit-interval constant is not this interval's stream.
    let wide = scenario(KEY, (0xc120_0000, 0x4120_0000), 5);
    let unit = lanes(&scenario(KEY, UNIT, 5));
    assert!(!wide.judge(&values(5, &unit)));
}

#[test]
fn uniform_typed_judge_rejects_wrong_error_kind_atomicity_and_values_for_an_error() {
    let refused = scenario(KEY, (f32::NAN.to_bits(), ONE), 4);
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
        ErrorKind::Shape,
        false,
        ValidationErrorKind::Operation
    )));
    assert!(!refused.judge(&failure(ErrorKind::Shape, true, ValidationErrorKind::Setup)));
    assert!(!refused.judge(&values(4, &[0, 0, 0, 0])));
    assert!(refused.judge(&library(&refused)));

    let layout = scenario(KEY, UNIT, u64::MAX);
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
    let accepted = scenario(KEY, UNIT, 2);
    assert!(!accepted.judge(&failure(
        ErrorKind::Shape,
        true,
        ValidationErrorKind::Operation
    )));
}

#[test]
fn uniform_typed_oracle_is_bit_exact_where_an_f32_interpolation_is_not() {
    let mut next = generator(3);
    let mut f32_misses = 0;
    for _ in 0..300 {
        let loc = f32::from_bits(0x3000_0000 | (next() as u32 & 0x0fff_ffff));
        let scale = f32::from_bits(0x3000_0000 | (next() as u32 & 0x0fff_ffff));
        if !(loc + scale).is_finite() {
            continue;
        }
        let key = (next(), next() >> 1);
        let expected = lanes(&scenario(key, (loc.to_bits(), scale.to_bits()), 20));
        // The same stream interpolated in F32 is a different function.
        let in_f32: Vec<u32> = (0..20)
            .map(|index| {
                let word = super::super::oracle::stream_word(key.0, key.1 + index);
                let unit = (word >> 40) as f32 / 16_777_216.0;
                (loc + scale * unit).to_bits()
            })
            .collect();
        f32_misses += usize::from(in_f32 != expected);
    }
    assert!(f32_misses > 50, "{f32_misses}");
}

#[test]
fn uniform_typed_wire_is_the_unchanged_48_byte_request() {
    for count in [0u64, 1, 3, 17, 65_537] {
        let legacy = crate::correctness::construction::request("uniform", count, 1);
        let typed = scenario(KEY, UNIT, count);
        assert_eq!(typed.wire().encode(), legacy.attributes());
        assert_eq!(typed.wire().encode().len(), 48);
        assert_eq!(UniformScenario::decode(legacy.attributes()).unwrap(), typed);
    }
    let request = scenario((0x1234, 0x5678), (0x1234_5678, 0x0abc_def0), 9)
        .case_request("case")
        .unwrap();
    assert_eq!(request.attributes().len(), 48);
    assert_eq!(
        ConstructionWords::decode(request.attributes()).unwrap().0,
        [9, 0x1234, 0x5678, 0x1234_5678, 0x0abc_def0, 0]
    );
}

#[test]
fn uniform_typed_decode_refuses_foreign_wires() {
    let good = scenario(KEY, UNIT, 3).wire();
    let bad = [
        [3, 23, 7, 1 << 32, u64::from(ONE), 0],
        [3, 23, 7, 0, 1 << 32, 0],
        [3, 23, 7, 0, u64::from(ONE), 1],
    ];
    assert!(UniformScenario::decode(&good.encode()).is_ok());
    for words in bad {
        assert_eq!(
            UniformScenario::decode(&ConstructionWords(words).encode())
                .unwrap_err()
                .kind(),
            ValidationErrorKind::Setup,
            "{words:?}"
        );
    }
    let mut short = good.encode();
    short.pop();
    assert!(UniformScenario::decode(&short).is_err());
}

#[test]
fn uniform_typed_names_carry_interval_key_count_and_outcome() {
    assert_eq!(
        scenario(KEY, UNIT, 3).name(),
        "uniform_typed_00000000_3f800000_s17_c7_n3_values"
    );
    assert_eq!(
        scenario((1, u64::MAX), (f32::NAN.to_bits(), ONE), 0).name(),
        "uniform_typed_7fc00000_3f800000_s1_cffffffffffffffff_n0_errorshape"
    );
    assert_eq!(
        scenario(KEY, UNIT, u64::MAX).name(),
        "uniform_typed_00000000_3f800000_s17_c7_n18446744073709551615_errorlayout"
    );
    let mut names = std::collections::HashSet::new();
    for interval in [
        (0, ONE),
        (NEGATIVE_ZERO, ONE),
        (0, NEGATIVE_ZERO),
        (ONE, MAX),
    ] {
        for key in [(0, 0), (0, 1), (1, 0)] {
            for count in [0u64, 1] {
                let name = scenario(key, interval, count).name();
                assert!(name.starts_with(SCENARIO_PREFIX));
                assert!(!name.starts_with("construction_"));
                assert!(names.insert(name));
            }
        }
    }
    assert_eq!(names.len(), 24);
}
