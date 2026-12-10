//! Judge fault sensitivity, wire and name identity, and the unchanged legacy request.
use train_station::ErrorKind;

use super::super::{LinspaceScenario, SCENARIO_PREFIX};
use crate::ValidationErrorKind;
use crate::contract::ConstructionWords;
use crate::correctness::linspace_typed::tests::{
    MAX, NEGATIVE_MAX, NEGATIVE_ONE, NEGATIVE_ZERO, ONE, generator, lanes, library, scenario,
};
use crate::worker::{EncodedTensor, WorkerOutcome};

fn values(count: u64, lanes: &[u32]) -> WorkerOutcome {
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
fn linspace_typed_judge_rejects_one_ulp_zero_sign_endpoint_shape_and_width_faults() {
    let scenario = scenario((0x3fc0_0000, 0x4010_0000), 7);
    let honest = lanes(&scenario);
    assert!(scenario.judge(&values(7, &honest)));
    assert!(scenario.judge(&library(&scenario)));

    for index in 0..7 {
        for delta in [1u32, u32::MAX] {
            let mut faulty = honest.clone();
            faulty[index] = faulty[index].wrapping_add(delta);
            assert!(!scenario.judge(&values(7, &faulty)), "lane {index}");
        }
    }
    let mut swapped = honest.clone();
    swapped.reverse();
    assert!(!scenario.judge(&values(7, &swapped)));
    let mut dropped = honest.clone();
    dropped[0] = dropped[1];
    assert!(!scenario.judge(&values(7, &dropped)), "dropped start");
    dropped = honest.clone();
    dropped[6] = dropped[5];
    assert!(!scenario.judge(&values(7, &dropped)), "dropped end");
    assert!(!scenario.judge(&values(6, &honest[..6])), "dropped lane");
    assert!(!scenario.judge(&values(8, &[honest.clone(), vec![0]].concat())));
    assert!(!scenario.judge(&values(7, &honest[..6])), "short bytes");
    let wide = WorkerOutcome::Outputs(vec![EncodedTensor::new(
        vec![7],
        honest
            .iter()
            .flat_map(|&lane| f64::from(f32::from_bits(lane)).to_le_bytes())
            .collect(),
    )]);
    assert!(!scenario.judge(&wide), "F64 bytes");
    assert!(!scenario.judge(&failure(
        ErrorKind::Shape,
        true,
        ValidationErrorKind::Operation
    )));

    // A positive interior zero is not a negative one.
    let zero = crate::correctness::linspace_typed::tests::scenario((NEGATIVE_ONE, ONE), 3);
    assert!(zero.judge(&values(3, &[NEGATIVE_ONE, 0, ONE])));
    assert!(!zero.judge(&values(3, &[NEGATIVE_ONE, NEGATIVE_ZERO, ONE])));
}

#[test]
fn linspace_typed_judge_rejects_wrong_error_kind_atomicity_and_values_for_an_error() {
    let refused = scenario((f32::NAN.to_bits(), ONE), 4);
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

    let layout = scenario((0, ONE), u64::MAX);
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
}

#[test]
fn linspace_typed_oracle_is_bit_exact_where_a_f32_or_end_anchored_formula_is_not() {
    let mut next = generator(3);
    let (mut f32_misses, mut end_misses) = (0, 0);
    for _ in 0..400 {
        let (start, end) = (f32::from_bits(next() as u32), f32::from_bits(next() as u32));
        if !(start.is_finite() && end.is_finite()) {
            continue;
        }
        let count = 2 + next() % 40;
        let expected = lanes(&scenario((start.to_bits(), end.to_bits()), count));
        // ATen-style F32 arithmetic and the end-anchored F64 form are different functions.
        let step = (end - start) / (count - 1) as f32;
        let in_f32: Vec<u32> = (0..count)
            .map(|i| match i {
                0 => start.to_bits(),
                i if i + 1 == count => end.to_bits(),
                i => (start + step * i as f32).to_bits(),
            })
            .collect();
        let anchored: Vec<u32> = (0..count)
            .map(|i| match i {
                0 => start.to_bits(),
                i if i + 1 == count => end.to_bits(),
                i => (f64::from(end)
                    - (f64::from(end) - f64::from(start))
                        * ((count - 1 - i) as f64 / (count - 1) as f64))
                    .to_bits() as u32,
            })
            .collect();
        f32_misses += usize::from(in_f32 != expected);
        end_misses += usize::from(anchored != expected);
    }
    assert!(f32_misses > 50, "{f32_misses}");
    assert!(end_misses > 50, "{end_misses}");
    // The accepted overflow-free interpolation of the extreme range.
    assert_eq!(
        lanes(&scenario((NEGATIVE_MAX, MAX), 3)),
        [NEGATIVE_MAX, 0, MAX]
    );
}

#[test]
fn linspace_typed_wire_is_the_unchanged_48_byte_request() {
    for count in [0u64, 1, 3, 17, 65_537] {
        let legacy = crate::correctness::construction::request("linspace", count, 1);
        let typed = scenario((NEGATIVE_ONE, ONE), count);
        assert_eq!(typed.wire().encode(), legacy.attributes());
        assert_eq!(typed.wire().encode().len(), 48);
        assert_eq!(
            LinspaceScenario::decode(legacy.attributes()).unwrap(),
            typed
        );
    }
    let request = scenario((0x1234_5678, 0x9abc_def0), 9)
        .case_request("case")
        .unwrap();
    assert_eq!(request.attributes().len(), 48);
    assert_eq!(
        ConstructionWords::decode(request.attributes()).unwrap().0,
        [9, 23, 7, 0x1234_5678, 0x9abc_def0, 0]
    );
}

#[test]
fn linspace_typed_decode_refuses_foreign_wires() {
    let good = scenario((0, ONE), 3).wire();
    let mut bad = vec![good.0];
    bad.extend([
        [3, 24, 7, 0, u64::from(ONE), 0],
        [3, 23, 8, 0, u64::from(ONE), 0],
        [3, 23, 7, 1 << 32, u64::from(ONE), 0],
        [3, 23, 7, 0, 1 << 32, 0],
        [3, 23, 7, 0, u64::from(ONE), 1],
    ]);
    assert!(LinspaceScenario::decode(&ConstructionWords(bad[0]).encode()).is_ok());
    for words in &bad[1..] {
        assert_eq!(
            LinspaceScenario::decode(&ConstructionWords(*words).encode())
                .unwrap_err()
                .kind(),
            ValidationErrorKind::Setup,
            "{words:?}"
        );
    }
    let mut short = good.encode();
    short.pop();
    assert!(LinspaceScenario::decode(&short).is_err());
}

#[test]
fn linspace_typed_names_carry_endpoints_count_and_outcome() {
    assert_eq!(
        scenario((NEGATIVE_ONE, ONE), 3).name(),
        "linspace_typed_bf800000_3f800000_n3_values"
    );
    assert_eq!(
        scenario((f32::NAN.to_bits(), ONE), 0).name(),
        "linspace_typed_7fc00000_3f800000_n0_errorshape"
    );
    assert_eq!(
        scenario((0, 0), u64::MAX).name(),
        "linspace_typed_00000000_00000000_n18446744073709551615_errorlayout"
    );
    let mut names = std::collections::HashSet::new();
    for endpoints in [(0, 0), (NEGATIVE_ZERO, 0), (0, NEGATIVE_ZERO), (ONE, MAX)] {
        for count in [0u64, 1, 2, 3] {
            let name = scenario(endpoints, count).name();
            assert!(name.starts_with(SCENARIO_PREFIX));
            assert!(!name.starts_with("construction_"));
            assert!(names.insert(name));
        }
    }
    assert_eq!(names.len(), 16);
}
