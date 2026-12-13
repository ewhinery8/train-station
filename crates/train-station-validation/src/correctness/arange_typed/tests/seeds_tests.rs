//! The shipped typed `arange` set: identities, obligations, cases and the native class check.
use std::collections::HashSet;

use train_station::ErrorKind;

use super::super::scenarios::{NativeOutcome, shipped};
use super::super::{ArangeScenario, Expected, cases, ledger_rows, native_check, native_of};
use crate::contract::{RangeKind, RangePlacement, TypedArange};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote};
use crate::worker::{EncodedTensor, WorkerOutcome};

fn count_of(class: NativeOutcome) -> usize {
    shipped()
        .iter()
        .filter(|(_, native)| *native == class)
        .count()
}

#[test]
fn shipped_set_has_unique_identities_and_one_obligation_per_scenario() {
    let names: HashSet<_> = shipped()
        .iter()
        .map(|(scenario, _)| scenario.name())
        .collect();
    assert_eq!(names.len(), shipped().len());

    let rows = ledger_rows();
    let ids: HashSet<_> = rows.iter().map(|row| row.id().to_string()).collect();
    assert_eq!(rows.len(), shipped().len());
    assert_eq!(ids.len(), rows.len());

    for (case, row) in cases().iter().zip(&rows) {
        assert_eq!(case.obligation_ids, [row.id().to_string()]);
        assert_eq!(case.checks, row.checks());
        assert_eq!(case.family, "arange");
        assert_eq!(case.path, "arange_cpu");
    }
}

#[test]
fn every_native_class_and_both_outcomes_are_shipped() {
    for class in [
        NativeOutcome::Agrees,
        NativeOutcome::Refuses,
        NativeOutcome::OtherValues,
        NativeOutcome::NoAnalogue,
    ] {
        assert!(count_of(class) >= 3, "{class:?}");
    }

    assert!(
        shipped()
            .iter()
            .any(|(scenario, _)| scenario.expected_error() == Some(ErrorKind::Device))
    );
    assert!(
        shipped()
            .iter()
            .any(|(scenario, _)| scenario.expected_error() == Some(ErrorKind::Shape))
    );
    assert!(
        shipped()
            .iter()
            .any(|(scenario, _)| matches!(scenario.expected, Expected::Values { count: 0, .. }))
    );
}

#[test]
fn classes_map_to_obligation_kind_reference_and_native_check() {
    for ((scenario, native), row) in shipped().iter().zip(ledger_rows()) {
        let (kind, reference) = match native {
            NativeOutcome::Agrees => (ObligationKind::SupportedDomain, ReferenceNote::Available),
            NativeOutcome::NoAnalogue => (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Unavailable,
            ),
            _ => (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Available,
            ),
        };

        assert_eq!(row.kind(), kind, "{}", scenario.name());
        assert_eq!(row.reference(), reference);

        let carried = native_check(scenario.expected_error(), *native);
        assert_eq!(carried.is_none(), *native == NativeOutcome::NoAnalogue);

        if let Some(kind) = carried {
            assert!(row.checks().contains(&kind));
        }

        if scenario.expected_error().is_some() {
            assert_eq!(row.checks(), [CheckKind::ExpectedError]);
        }
    }
}

fn scenario(source: RangeKind, bounds: [u128; 3], target: Option<RangeKind>) -> ArangeScenario {
    ArangeScenario::new(
        TypedArange::try_new(source, bounds, (target, RangePlacement::Unplaced)).unwrap(),
    )
    .unwrap()
}

fn values(scenario: &ArangeScenario) -> WorkerOutcome {
    let Expected::Values { count, bytes } = &scenario.expected else {
        panic!("values scenario")
    };

    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![*count as u64], bytes.clone())])
}

fn refusal(kind: ErrorKind) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: crate::ValidationErrorKind::Operation,
        message: String::new(),
        operation_kind: Some(kind),
        mutation_atomic: true,
    }
}

#[test]
fn a_class_holds_only_for_its_own_native_outcome() {
    let ok = scenario(RangeKind::I64, [0, 3, 1], Some(RangeKind::I64));
    let same = values(&ok);
    let bad = WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![3], vec![0; 24])]);

    assert!(NativeOutcome::Agrees.holds(&ok.expected, &same));
    assert!(!NativeOutcome::Agrees.holds(&ok.expected, &bad));
    assert!(!NativeOutcome::Agrees.holds(&ok.expected, &refusal(ErrorKind::Shape)));
    assert!(NativeOutcome::Refuses.holds(&ok.expected, &refusal(ErrorKind::Shape)));
    assert!(!NativeOutcome::Refuses.holds(&ok.expected, &refusal(ErrorKind::Device)));
    assert!(!NativeOutcome::Refuses.holds(&ok.expected, &same));
    assert!(NativeOutcome::OtherValues.holds(&ok.expected, &bad));
    assert!(!NativeOutcome::OtherValues.holds(&ok.expected, &same));

    let failing = scenario(RangeKind::I64, [0, 3, 0], Some(RangeKind::I64));
    assert!(NativeOutcome::Agrees.holds(&failing.expected, &refusal(ErrorKind::Shape)));
    assert!(!NativeOutcome::Agrees.holds(&failing.expected, &refusal(ErrorKind::Device)));
    assert!(!NativeOutcome::Agrees.holds(&failing.expected, &same));
    assert!(NativeOutcome::OtherValues.holds(&failing.expected, &same));
    assert!(!NativeOutcome::OtherValues.holds(&failing.expected, &refusal(ErrorKind::Shape)));

    let setup = WorkerOutcome::Failure {
        kind: crate::ValidationErrorKind::Setup,
        message: String::new(),
        operation_kind: None,
        mutation_atomic: true,
    };
    assert!(NativeOutcome::NoAnalogue.holds(&ok.expected, &setup));
    assert!(!NativeOutcome::NoAnalogue.holds(&ok.expected, &same));
}

#[test]
fn a_request_outside_the_shipped_set_has_no_native_class() {
    let outside = scenario(RangeKind::I16, [0, 7, 3], Some(RangeKind::I16));
    assert_eq!(native_of(&outside), None);

    let (inside, class) = &shipped()[0];
    assert_eq!(native_of(inside), Some(*class));
}
