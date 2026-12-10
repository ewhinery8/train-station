//! The shipped typed `normal` set: identities, obligations, cases and the native class check.
use std::collections::HashSet;

use train_station::ErrorKind;

use super::super::scenarios::shipped;
use super::super::{NormalScenario, cases, ledger_rows, native_of};
use crate::correctness::arange_typed::{Expected, NativeOutcome, native_check};
use crate::correctness::{CheckKind, EquivalenceKind, ObligationKind, ReferenceNote};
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
    assert_eq!(shipped().len(), 72);

    let rows = ledger_rows();
    let ids: HashSet<_> = rows.iter().map(|row| row.id().to_string()).collect();
    assert_eq!(rows.len(), shipped().len());
    assert_eq!(ids.len(), rows.len());

    for (case, row) in cases().iter().zip(&rows) {
        assert_eq!(case.obligation_ids, [row.id().to_string()]);
        assert_eq!(case.checks, row.checks());
        assert_eq!(case.family, "normal");
        assert_eq!(case.path, "normal_cpu");
        assert!(case.force_path.is_none());
    }
}

#[test]
fn shipped_set_never_reuses_a_legacy_identity_or_the_other_constructors() {
    let legacy: HashSet<_> = crate::correctness::construction::cases("normal")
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
        NativeOutcome::SameDistribution,
        NativeOutcome::OtherValues,
        NativeOutcome::DifferentRefusal,
    ] {
        assert!(count_of(class) >= 2, "{class:?}");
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
    // A distribution class never carries an error scenario: there is no sample to judge.
    assert!(shipped().iter().all(|(scenario, native)| {
        *native != NativeOutcome::SameDistribution || scenario.expected_error().is_none()
    }));
}

#[test]
fn classes_map_to_obligation_kind_reference_and_native_check() {
    for (((scenario, native), row), case) in shipped().iter().zip(ledger_rows()).zip(cases()) {
        let parity = matches!(
            native,
            NativeOutcome::Agrees | NativeOutcome::SameDistribution
        );
        let kind = if parity {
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
            None if parity => assert!(
                row.checks().contains(&CheckKind::ForwardValues),
                "{}",
                scenario.name()
            ),
            None => assert_eq!(
                row.checks(),
                [CheckKind::ForwardStructure, CheckKind::AccuracyOracle]
            ),
        }
        let equivalence = match native {
            NativeOutcome::Agrees => EquivalenceKind::Direct,
            NativeOutcome::SameDistribution => EquivalenceKind::NativeContractOnly,
            _ => EquivalenceKind::WorkspaceDivergence,
        };
        assert_eq!(case.equivalence, equivalence.as_str());
    }
}

fn scenario(key: (u64, u64), parameters: (f32, f32), count: u64) -> NormalScenario {
    NormalScenario::new(key, (parameters.0.to_bits(), parameters.1.to_bits()), count).unwrap()
}

fn tensor(count: usize, bytes: Vec<u8>) -> WorkerOutcome {
    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![count as u64], bytes)])
}

fn values(scenario: &NormalScenario) -> WorkerOutcome {
    let Expected::Values { count, bytes } = &scenario.expected else {
        panic!("values scenario")
    };

    tensor(*count, bytes.clone())
}

/// `lanes` as an F32 payload: not the oracle's stream.
fn payload(lanes: &[f32]) -> WorkerOutcome {
    tensor(
        lanes.len(),
        lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect(),
    )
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
    let ok = scenario((5, 0), (0.0, 1.0), 3);
    let same = values(&ok);
    let inside = payload(&[-1.0, 0.0, 2.5]);
    let outside = payload(&[-1.0, 0.0, 9.0]);

    assert!(ok.native_holds(NativeOutcome::Agrees, &same));
    assert!(!ok.native_holds(NativeOutcome::Agrees, &inside));
    assert!(ok.native_holds(NativeOutcome::SameDistribution, &inside));
    // The same bytes are the Agrees class, a payload beyond the standard-value bound is neither.
    assert!(!ok.native_holds(NativeOutcome::SameDistribution, &same));
    assert!(!ok.native_holds(NativeOutcome::SameDistribution, &outside));
    assert!(!ok.native_holds(NativeOutcome::SameDistribution, &payload(&[f32::NAN; 3])));
    assert!(!ok.native_holds(NativeOutcome::SameDistribution, &refusal(ErrorKind::Shape)));
    assert!(ok.native_holds(NativeOutcome::OtherValues, &inside));
    assert!(!ok.native_holds(NativeOutcome::OtherValues, &same));

    // The declared parameters set the reach: the same lanes are inside for `(0, 6)`.
    let wide = scenario((5, 0), (0.0, 6.0), 3);
    assert!(wide.native_holds(NativeOutcome::SameDistribution, &outside));

    let nan_loc = scenario((3, 0), (f32::NAN, 1.0), 1);
    assert_eq!(nan_loc.expected_error(), Some(ErrorKind::Shape));
    assert!(nan_loc.native_holds(NativeOutcome::OtherValues, &payload(&[f32::NAN])));
    assert!(!nan_loc.native_holds(NativeOutcome::OtherValues, &refusal(ErrorKind::Shape)));
    assert!(nan_loc.native_holds(NativeOutcome::Agrees, &refusal(ErrorKind::Shape)));
    assert!(!nan_loc.native_holds(NativeOutcome::Agrees, &payload(&[f32::NAN])));
    assert!(!nan_loc.native_holds(NativeOutcome::SameDistribution, &payload(&[0.5])));

    let exhausted = scenario((3, u64::MAX), (0.0, 1.0), 1);
    assert_eq!(exhausted.expected_error(), Some(ErrorKind::Shape));
    assert!(exhausted.native_holds(NativeOutcome::OtherValues, &payload(&[0.5])));
    assert!(!exhausted.native_holds(NativeOutcome::OtherValues, &refusal(ErrorKind::Shape)));

    let layout = scenario((23, 7), (0.0, 1.0), u64::MAX);
    assert_eq!(layout.expected_error(), Some(ErrorKind::Layout));
    assert!(layout.native_holds(NativeOutcome::DifferentRefusal, &refusal(ErrorKind::Shape)));
    assert!(!layout.native_holds(NativeOutcome::DifferentRefusal, &refusal(ErrorKind::Layout)));
    assert!(!layout.native_holds(NativeOutcome::DifferentRefusal, &payload(&[0.5])));
    assert!(layout.native_holds(NativeOutcome::Agrees, &refusal(ErrorKind::Layout)));

    // A zero scale compares signed zeros bit for bit under `Agrees` and by value only under
    // the distribution judge, so `-0.0` lanes behind a `+0.0` request are a difference.
    let zero = scenario((1, 3), (-0.0, 0.0), 2);
    assert!(zero.native_holds(NativeOutcome::Agrees, &values(&zero)));
    assert!(!zero.native_holds(NativeOutcome::Agrees, &payload(&[0.0, -0.0])));
    assert!(zero.native_holds(NativeOutcome::OtherValues, &payload(&[0.0, -0.0])));
}

#[test]
fn a_request_outside_the_shipped_set_has_no_native_class() {
    let outside = scenario((9, 9), (0.0, 1.0), 6);
    assert_eq!(native_of(&outside), None);

    let (inside, class) = &shipped()[0];
    assert_eq!(native_of(inside), Some(*class));
}
