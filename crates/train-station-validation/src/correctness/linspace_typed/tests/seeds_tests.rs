//! The shipped typed `linspace` set: identities, obligations, cases and the native class check.
use std::collections::HashSet;

use train_station::ErrorKind;

use super::super::scenarios::shipped;
use super::super::{LinspaceScenario, cases, ledger_rows, native_of};
use crate::correctness::arange_typed::{Expected, NativeOutcome, native_check};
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
    assert_eq!(shipped().len(), 37);

    let rows = ledger_rows();
    let ids: HashSet<_> = rows.iter().map(|row| row.id().to_string()).collect();
    assert_eq!(rows.len(), shipped().len());
    assert_eq!(ids.len(), rows.len());

    for (case, row) in cases().iter().zip(&rows) {
        assert_eq!(case.obligation_ids, [row.id().to_string()]);
        assert_eq!(case.checks, row.checks());
        assert_eq!(case.family, "linspace");
        assert_eq!(case.path, "linspace_cpu");
        assert!(case.force_path.is_none());
    }
}

#[test]
fn shipped_set_never_reuses_a_legacy_identity_or_the_other_constructors() {
    let legacy: HashSet<_> = crate::correctness::construction::cases("linspace")
        .unwrap()
        .into_iter()
        .map(|case| case.scenario)
        .collect();
    assert_eq!(legacy.len(), 5);
    for case in cases() {
        assert!(case.scenario.starts_with(super::super::SCENARIO_PREFIX));
        assert!(!legacy.contains(&case.scenario));
    }
}

#[test]
fn every_native_class_and_both_outcomes_are_shipped() {
    for class in [
        NativeOutcome::Agrees,
        NativeOutcome::OtherValues,
        NativeOutcome::DifferentRefusal,
    ] {
        assert!(count_of(class) >= 3, "{class:?}");
    }
    assert_eq!(count_of(NativeOutcome::NoAnalogue), 0);
    assert_eq!(count_of(NativeOutcome::Refuses), 0);

    let kinds: HashSet<_> = shipped()
        .iter()
        .filter_map(|(scenario, _)| scenario.expected_error())
        .collect();
    assert_eq!(kinds, HashSet::from([ErrorKind::Shape, ErrorKind::Layout]));
    assert!(
        shipped()
            .iter()
            .any(|(scenario, _)| matches!(scenario.expected, Expected::Values { count: 0, .. }))
    );
}

#[test]
fn classes_map_to_obligation_kind_reference_and_native_check() {
    for ((scenario, native), row) in shipped().iter().zip(ledger_rows()) {
        let kind = if *native == NativeOutcome::Agrees {
            ObligationKind::SupportedDomain
        } else {
            ObligationKind::WorkspaceDivergence
        };
        assert_eq!(row.kind(), kind, "{}", scenario.name());
        assert_eq!(row.reference(), ReferenceNote::Available);

        let carried = native_check(scenario.expected_error(), *native);
        assert!(carried.is_some_and(|kind| row.checks().contains(&kind)));
        match scenario.expected_error() {
            Some(_) => assert_eq!(row.checks(), [CheckKind::ExpectedError]),
            None if *native == NativeOutcome::Agrees => assert!(
                row.checks().contains(&CheckKind::ForwardValues),
                "{}",
                scenario.name()
            ),
            None => assert_eq!(
                row.checks(),
                [CheckKind::ForwardStructure, CheckKind::AccuracyOracle]
            ),
        }
    }
}

fn scenario(endpoints: (u32, u32), count: u64) -> LinspaceScenario {
    LinspaceScenario::new(endpoints, count).unwrap()
}

fn values(scenario: &LinspaceScenario) -> WorkerOutcome {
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
    let ok = scenario((0xbf80_0000, 0x3f80_0000), 3);
    let same = values(&ok);
    let off_by_one_bit = WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![3], {
        let Expected::Values { bytes, .. } = &ok.expected else {
            unreachable!()
        };
        let mut bytes = bytes.clone();
        bytes[4] ^= 1;
        bytes
    })]);

    assert!(NativeOutcome::Agrees.holds(&ok.expected, &same));
    assert!(!NativeOutcome::Agrees.holds(&ok.expected, &off_by_one_bit));
    assert!(!NativeOutcome::Agrees.holds(&ok.expected, &refusal(ErrorKind::Shape)));
    assert!(NativeOutcome::OtherValues.holds(&ok.expected, &off_by_one_bit));
    assert!(!NativeOutcome::OtherValues.holds(&ok.expected, &same));
    assert!(!NativeOutcome::DifferentRefusal.holds(&ok.expected, &refusal(ErrorKind::Shape)));

    let layout = scenario((0, 0x3f80_0000), u64::MAX);
    assert_eq!(layout.expected_error(), Some(ErrorKind::Layout));
    assert!(NativeOutcome::DifferentRefusal.holds(&layout.expected, &refusal(ErrorKind::Shape)));
    assert!(!NativeOutcome::DifferentRefusal.holds(&layout.expected, &refusal(ErrorKind::Layout)));
    assert!(!NativeOutcome::DifferentRefusal.holds(&layout.expected, &same));
    assert!(NativeOutcome::Agrees.holds(&layout.expected, &refusal(ErrorKind::Layout)));
    assert!(!NativeOutcome::Agrees.holds(&layout.expected, &refusal(ErrorKind::Shape)));

    let nonfinite = scenario((f32::NAN.to_bits(), 0x3f80_0000), 3);
    assert!(NativeOutcome::OtherValues.holds(&nonfinite.expected, &same));
    assert!(!NativeOutcome::OtherValues.holds(&nonfinite.expected, &refusal(ErrorKind::Shape)));
    assert!(NativeOutcome::Agrees.holds(&nonfinite.expected, &refusal(ErrorKind::Shape)));
}

#[test]
fn a_request_outside_the_shipped_set_has_no_native_class() {
    let outside = scenario((0, 0x3f80_0000), 6);
    assert_eq!(native_of(&outside), None);

    let (inside, class) = &shipped()[0];
    assert_eq!(native_of(inside), Some(*class));
}
