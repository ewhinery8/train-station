//! Seed cases and ledger obligations of the shipped typed `arange` scenarios. Each scenario keeps
//! its own obligation: reference parity where the native call agrees with the oracle, and a
//! workspace divergence (with the native class recorded) where it does not.
use train_station::ErrorKind;

use super::ArangeScenario;
use crate::contract::{ArangeTypedValidation, ValidationOperation};
use crate::correctness::arange_typed::scenarios::{NativeOutcome, native_of, shipped};
use crate::correctness::cases::SeedCase;
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};

const FAMILY: &str = "arange";
const PATH: &str = "arange_cpu";
const PARITY: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const DIVERGENT: &[CheckKind] = &[CheckKind::ForwardStructure, CheckKind::AccuracyOracle];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle];
const ERROR: &[CheckKind] = &[CheckKind::ExpectedError];

/// The checks a constructor scenario carries, from its expected error and recorded native class.
pub(in crate::correctness) fn checks(
    expected_error: Option<ErrorKind>,
    native: NativeOutcome,
) -> &'static [CheckKind] {
    match (expected_error, native) {
        (Some(_), _) => ERROR,
        (None, NativeOutcome::Agrees | NativeOutcome::SameDistribution) => PARITY,
        (None, NativeOutcome::NoAnalogue) => INDEPENDENT,
        (None, _) => DIVERGENT,
    }
}

/// The check that carries the live native comparison, if the scenario has a native analogue.
pub(in crate::correctness) fn native_check(
    expected_error: Option<ErrorKind>,
    native: NativeOutcome,
) -> Option<CheckKind> {
    match (expected_error, native) {
        (_, NativeOutcome::NoAnalogue) => None,
        (Some(_), _) => Some(CheckKind::ExpectedError),
        (None, NativeOutcome::Agrees | NativeOutcome::SameDistribution) => {
            Some(CheckKind::ForwardValues)
        }
        (None, _) => Some(CheckKind::ForwardStructure),
    }
}

/// The obligation kind and reference note a recorded native class prescribes: parity where the
/// native call agrees or samples the same distribution, a workspace divergence otherwise
/// (without a reference when none exists).
pub(in crate::correctness) fn obligation(native: NativeOutcome) -> (ObligationKind, ReferenceNote) {
    match native {
        NativeOutcome::Agrees | NativeOutcome::SameDistribution => {
            (ObligationKind::SupportedDomain, ReferenceNote::Available)
        }
        NativeOutcome::NoAnalogue => (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Unavailable,
        ),
        _ => (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Available,
        ),
    }
}

fn row(scenario: &ArangeScenario, native: NativeOutcome) -> LedgerRow {
    let (kind, reference) = obligation(native);

    LedgerRow::new_typed(
        (
            FAMILY,
            0,
            PATH,
            &scenario.name(),
            scenario.request.output().dtype().name(),
        ),
        kind,
        (reference, checks(scenario.expected_error(), native)),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    shipped()
        .iter()
        .map(|(scenario, native)| row(scenario, *native))
        .collect()
}

/// The case a typed scenario is shipped as; `native` defaults to candidate-only for a request
/// outside the shipped set.
pub(in crate::correctness) fn seed_case(scenario: &ArangeScenario) -> SeedCase {
    let native = native_of(scenario).unwrap_or(NativeOutcome::NoAnalogue);
    let ledger = row(scenario, native);
    let name = scenario.name();
    let equivalence = if native == NativeOutcome::Agrees {
        EquivalenceKind::Direct
    } else {
        EquivalenceKind::WorkspaceDivergence
    };

    SeedCase {
        case_id: format!("{FAMILY}-{name}-0"),
        family: FAMILY.to_string(),
        path: PATH.to_string(),
        contract: ArangeTypedValidation::contract(),
        fixture: crate::Fixture::new(vec![], vec![]),
        attributes: scenario.request.encode(),
        scenario: name,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: 0,
        expected_error: scenario.expected_error().is_some(),
        expected_error_kind: scenario.expected_error(),
        seed: None,
        seed_wide: None,
        force_path: None,
        checks: ledger.checks().to_vec(),
        equivalence: equivalence.as_str(),
        gap: false,
    }
}

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    shipped()
        .iter()
        .map(|(scenario, _)| seed_case(scenario))
        .collect()
}
