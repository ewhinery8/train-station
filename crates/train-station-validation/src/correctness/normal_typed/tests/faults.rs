//! Exact judge fault sensitivity, wire and name identity, and the unchanged legacy request.
use train_station::ErrorKind;

use super::super::{NormalScenario, SCENARIO_PREFIX};
use crate::ValidationErrorKind;
use crate::contract::ConstructionWords;
use crate::correctness::normal_typed::tests::{
    KEY, MAX, NEGATIVE_MAX, NEGATIVE_ZERO, ONE, UNIT, lanes, library, scenario,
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
fn normal_typed_judge_rejects_one_ulp_swapped_counter_and_shape_faults() {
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
    let shifted = lanes(&crate::correctness::normal_typed::tests::scenario(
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
    let zero = crate::correctness::normal_typed::tests::scenario(KEY, (NEGATIVE_ZERO, 0), 2);
    assert!(zero.judge(&values(2, &[NEGATIVE_ZERO; 2])));
    assert!(!zero.judge(&values(2, &[0, 0])), "zero sign lost");
}

#[test]
fn normal_typed_judge_rejects_sin_for_cos_swapped_substreams_and_a_missing_one() {
    use super::super::oracle::stream_word;

    let parameters = (0x4120_0000, 0x4000_0000); // loc 10, scale 2
    let honest = scenario(KEY, parameters, 12);
    let honest_lanes = lanes(&honest);
    // Each fault is a function built by hand from the documented words.
    let first = |draw: u64, retry: u64, add: u64| {
        ((stream_word(KEY.0, draw, retry) >> 11) + add) as f64 / 9_007_199_254_740_992.0
    };
    let angle = |draw: u64, retry: u64| {
        (stream_word(KEY.0, draw, retry) >> 11) as f64
            * (std::f64::consts::TAU / 9_007_199_254_740_992.0)
    };
    let build = |standard: &dyn Fn(u64) -> f64| -> Vec<u32> {
        (0..12)
            .map(|index| ((10.0 + 2.0 * standard(KEY.1 + index)) as f32).to_bits())
            .collect()
    };
    let radius = |first: f64| (-2.0 * first.ln()).sqrt();
    assert_eq!(
        build(&|draw| radius(first(draw, 0, 1)) * angle(draw, 1).cos()),
        honest_lanes,
        "own construction from the documented words"
    );
    let sin_for_cos = build(&|draw| radius(first(draw, 0, 1)) * angle(draw, 1).sin());
    let swapped = build(&|draw| radius(first(draw, 1, 1)) * angle(draw, 0).cos());
    let shifted = build(&|draw| radius(first(draw + 1, 0, 1)) * angle(draw, 1).cos());
    for (name, faulty) in [
        ("sin", sin_for_cos),
        ("swapped substreams", swapped),
        ("shifted draw", shifted),
    ] {
        assert_ne!(faulty, honest_lanes, "{name}");
        assert!(!honest.judge(&values(12, &faulty)), "{name}");
    }
    assert!(honest.judge(&library(&honest)));

    // A missing `+ 1` in `first` moves it by 2^-53, below an F32 step, except at the two forced
    // extremes: `first = 0` (infinite radius) and `first = 1 - 2^-53` (a tiny nonzero value where
    // the definition publishes `loc`).
    for (seed_counter, honest_lane) in [
        ((0u64, 0u64), 0xc072_b465u32),
        ((0, 8_454_462_832_853_231_296), 0),
    ] {
        let extreme = scenario(seed_counter, UNIT, 1);
        assert_eq!(lanes(&extreme), [honest_lane]);
        let word = stream_word(seed_counter.0, seed_counter.1, 0) >> 11;
        let ang = (stream_word(seed_counter.0, seed_counter.1, 1) >> 11) as f64
            * (std::f64::consts::TAU / 9_007_199_254_740_992.0);
        let no_plus_one = (-2.0 * (word as f64 / 9_007_199_254_740_992.0).ln()).sqrt() * ang.cos();
        assert_ne!((no_plus_one as f32).to_bits(), honest_lane);
        assert!(!extreme.judge(&values(1, &[(no_plus_one as f32).to_bits()])));
    }
}

#[test]
fn normal_typed_judge_rejects_a_zero_scale_that_loses_loc_and_an_f32_combination() {
    let zero = scenario(KEY, (NEGATIVE_ZERO, 0), 2);
    assert!(zero.judge(&values(2, &[NEGATIVE_ZERO; 2])));
    assert!(!zero.judge(&values(2, &[0, 0])), "zero sign lost");
    let loc = scenario(KEY, (ONE, 0), 2);
    assert!(!loc.judge(&values(2, &[0; 2])));

    // The same stream combined in F32 arithmetic is a different function; some lanes differ.
    let parameters = (0x3f9e_b852, 0x3fb3_3333);
    let honest = lanes(&scenario(KEY, parameters, 400));
    let in_f32: Vec<u32> = (0..400u64)
        .map(|index| {
            let standard = super::super::oracle::standard(KEY.0, KEY.1 + index) as f32;
            (f32::from_bits(parameters.0) + f32::from_bits(parameters.1) * standard).to_bits()
        })
        .collect();
    let misses = in_f32
        .iter()
        .zip(&honest)
        .filter(|(ours, library)| ours != library)
        .count();
    assert!(misses > 20, "{misses}");
    assert!(!scenario(KEY, parameters, 400).judge(&values(400, &in_f32)));
}

#[test]
fn normal_typed_judge_rejects_the_unit_normal_for_other_parameters_and_an_overflow_row_read_as_finite()
 {
    // The unit-normal stream is not a nonunit pair's stream.
    let wide = scenario(KEY, (0x4120_0000, 0x4000_0000), 5);
    let unit = lanes(&scenario(KEY, UNIT, 5));
    assert!(!wide.judge(&values(5, &unit)));

    // An overflow row publishes infinities; the exact judge accepts only the oracle's.
    let overflow = scenario((0, 0), (0, 0x7f48_0000), 1);
    assert_eq!(lanes(&overflow), [0xff80_0000]);
    assert!(overflow.judge(&values(1, &[0xff80_0000])));
    assert!(!overflow.judge(&values(1, &[NEGATIVE_MAX])), "saturated");
    assert!(!overflow.judge(&values(1, &[f32::NAN.to_bits()])), "NaN");
    assert!(
        !overflow.judge(&values(1, &[0x7f80_0000])),
        "wrong infinity sign"
    );
    assert!(overflow.judge(&library(&overflow)));
}

#[test]
fn normal_typed_judge_rejects_wrong_error_kind_atomicity_and_values_for_an_error() {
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
fn normal_typed_wire_is_the_unchanged_48_byte_request() {
    for count in [0u64, 1, 3, 17, 65_537] {
        let legacy = crate::correctness::construction::request("normal", count, 1);
        let typed = scenario(KEY, UNIT, count);
        assert_eq!(typed.wire().encode(), legacy.attributes());
        assert_eq!(typed.wire().encode().len(), 48);
        assert_eq!(NormalScenario::decode(legacy.attributes()).unwrap(), typed);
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
fn normal_typed_decode_refuses_foreign_wires() {
    let good = scenario(KEY, UNIT, 3).wire();
    let bad = [
        [3, 23, 7, 1 << 32, u64::from(ONE), 0],
        [3, 23, 7, 0, 1 << 32, 0],
        [3, 23, 7, 0, u64::from(ONE), 1],
    ];
    assert!(NormalScenario::decode(&good.encode()).is_ok());
    for words in bad {
        assert_eq!(
            NormalScenario::decode(&ConstructionWords(words).encode())
                .unwrap_err()
                .kind(),
            ValidationErrorKind::Setup,
            "{words:?}"
        );
    }
    let mut short = good.encode();
    short.pop();
    assert!(NormalScenario::decode(&short).is_err());
}

#[test]
fn normal_typed_names_carry_parameters_key_count_and_outcome() {
    assert_eq!(
        scenario(KEY, UNIT, 3).name(),
        "normal_typed_00000000_3f800000_s17_c7_n3_values"
    );
    assert_eq!(
        scenario((1, u64::MAX), (f32::NAN.to_bits(), ONE), 0).name(),
        "normal_typed_7fc00000_3f800000_s1_cffffffffffffffff_n0_errorshape"
    );
    assert_eq!(
        scenario(KEY, UNIT, u64::MAX).name(),
        "normal_typed_00000000_3f800000_s17_c7_n18446744073709551615_errorlayout"
    );
    let mut names = std::collections::HashSet::new();
    for parameters in [
        (0, ONE),
        (NEGATIVE_ZERO, ONE),
        (0, NEGATIVE_ZERO),
        (ONE, MAX),
    ] {
        for key in [(0, 0), (0, 1), (1, 0)] {
            for count in [0u64, 1] {
                let name = scenario(key, parameters, count).name();
                assert!(name.starts_with(SCENARIO_PREFIX));
                assert!(!name.starts_with("construction_"));
                assert!(names.insert(name));
            }
        }
    }
    assert_eq!(names.len(), 24);
}
