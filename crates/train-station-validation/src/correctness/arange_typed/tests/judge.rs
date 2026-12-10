//! Judge fault sensitivity and the unchanged legacy scenarios.
use train_station::ErrorKind;

use super::super::SCENARIO_PREFIX;
use crate::ValidationErrorKind;
use crate::contract::RangeKind;
use crate::correctness::arange_typed::tests::{invoke, raw, scenario};
use crate::worker::{CandidateRegistry, EncodedTensor, WorkerOutcome};

fn outputs(count: usize, bytes: Vec<u8>) -> WorkerOutcome {
    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![count as u64], bytes)])
}

#[test]
fn construction_typed_judge_rejects_wrong_dtype_count_limit_and_error_faults() {
    let registry = CandidateRegistry::seed().unwrap();
    let floats = scenario(raw(RangeKind::I64, [0, 3, 1], Some(RangeKind::F64)));
    let honest = invoke(&registry, &floats.request);
    assert!(floats.judge(&honest));

    // I64 bytes of equal width are not F64 bytes: decoding by the requested dtype tells them apart.
    let integers: Vec<u8> = [0i64, 1, 2]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    assert!(!floats.judge(&outputs(3, integers)));

    let step = scenario(raw(RangeKind::I8, [0, 4, 1], None));
    let bytes = vec![0, 1, 2, 3];
    assert!(step.judge(&outputs(4, bytes.clone())));
    assert!(
        !step.judge(&outputs(3, bytes[..3].to_vec())),
        "dropped element"
    );
    assert!(
        !step.judge(&outputs(5, [bytes.clone(), vec![4]].concat())),
        "extra element"
    );
    assert!(
        !step.judge(&outputs(4, vec![0, 1, 2, 4])),
        "off by one value"
    );
    assert!(!step.judge(&WorkerOutcome::Outputs(vec![])), "no output");
    let wide_shape = WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![2, 2], bytes)]);
    assert!(!step.judge(&wide_shape), "wrong rank");

    // The neighbor of a representable limit is a different value.
    let top = u64::MAX as u128;
    let limit = scenario(raw(
        RangeKind::U128,
        [top - 2, top + 1, 1],
        Some(RangeKind::U64),
    ));
    assert!(limit.judge(&invoke(&registry, &limit.request)));
    let neighbor: Vec<u8> = [u64::MAX - 2, u64::MAX - 1, u64::MAX - 1]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    assert!(!limit.judge(&outputs(3, neighbor)));

    let refused = scenario(raw(RangeKind::I32, [0, 4, 0], None));
    assert!(refused.judge(&invoke(&registry, &refused.request)));
    let failure = |kind, atomic, operation_kind| WorkerOutcome::Failure {
        kind,
        message: String::new(),
        operation_kind,
        mutation_atomic: atomic,
    };
    let shape = Some(ErrorKind::Shape);
    assert!(refused.judge(&failure(ValidationErrorKind::Operation, true, shape)));
    assert!(!refused.judge(&failure(
        ValidationErrorKind::Operation,
        true,
        Some(ErrorKind::Device)
    )));
    assert!(!refused.judge(&failure(ValidationErrorKind::Operation, true, None)));
    assert!(!refused.judge(&failure(ValidationErrorKind::Operation, false, shape)));
    assert!(!refused.judge(&failure(ValidationErrorKind::Setup, true, shape)));
    assert!(!refused.judge(&outputs(0, vec![])));
    // A value outcome is not accepted where an error is expected, and the reverse.
    assert!(!step.judge(&failure(ValidationErrorKind::Operation, true, shape)));
}

#[test]
fn construction_legacy_scenarios_and_wire_stay_byte_identical() {
    use crate::contract::ConstructionWords;

    for family in super::super::super::construction::FAMILIES {
        let names: Vec<_> = super::super::super::construction::cases(family)
            .unwrap()
            .into_iter()
            .map(|case| case.scenario)
            .collect();
        let expected: Vec<_> = [0, 1, 3, 17, 65537]
            .iter()
            .map(|count| format!("construction_{count}"))
            .collect();
        assert_eq!(names, expected, "{family}");
        assert!(names.iter().all(|name| !name.starts_with(SCENARIO_PREFIX)));
    }
    let legacy = super::super::super::construction::request("arange", 3, 1);
    assert_eq!(
        legacy.attributes(),
        ConstructionWords([3, 23, 7, (-7i64) as u64, (-4i64) as u64, 1]).encode()
    );
}
