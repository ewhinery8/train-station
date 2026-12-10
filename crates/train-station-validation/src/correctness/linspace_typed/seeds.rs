//! Seed cases and ledger obligations of the shipped typed `linspace` scenarios. Each scenario
//! keeps its own obligation: reference parity where the native call agrees with the oracle and a
//! workspace divergence (with the native class recorded) where it does not.
use super::LinspaceScenario;
use crate::contract::{LinspaceValidation, ValidationOperation};
use crate::correctness::arange_typed::{NativeOutcome, checks, obligation};
use crate::correctness::cases::SeedCase;
use crate::correctness::linspace_typed::scenarios::{native_of, shipped};
use crate::correctness::{EquivalenceKind, LedgerRow};

const FAMILY: &str = "linspace";
const PATH: &str = "linspace_cpu";
const DTYPE: &str = "f32";

fn row(scenario: &LinspaceScenario, native: NativeOutcome) -> LedgerRow {
    let (kind, reference) = obligation(native);

    LedgerRow::new_typed(
        (FAMILY, 0, PATH, &scenario.name(), DTYPE),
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

/// The case a typed scenario is shipped as; a request outside the shipped set is candidate-only.
pub(in crate::correctness) fn seed_case(scenario: &LinspaceScenario) -> SeedCase {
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
        contract: LinspaceValidation::contract(),
        fixture: crate::Fixture::new(vec![], vec![]),
        attributes: scenario.wire().encode(),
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
