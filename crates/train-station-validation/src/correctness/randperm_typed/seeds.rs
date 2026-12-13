//! Seed cases and ledger obligations of the shipped typed `randperm` scenarios. Each scenario
//! keeps its own obligation: reference parity where the native call agrees with the oracle,
//! parity of the distribution contract where another library's shuffle satisfies it, and a
//! workspace divergence (with the native class recorded) where it does not.
use super::RandpermScenario;
use crate::contract::{RandpermValidation, ValidationOperation};
use crate::correctness::arange_typed::{NativeOutcome, checks, obligation};
use crate::correctness::cases::SeedCase;
use crate::correctness::randperm_typed::scenarios::{native_of, shipped};
use crate::correctness::{EquivalenceKind, LedgerRow};

const FAMILY: &str = "randperm";
const PATH: &str = "randperm_cpu";

fn row(scenario: &RandpermScenario, native: NativeOutcome) -> LedgerRow {
    let (kind, reference) = obligation(native);

    LedgerRow::new_typed(
        (
            FAMILY,
            0,
            PATH,
            &scenario.name(),
            scenario.kind.dtype().name(),
        ),
        kind,
        (reference, checks(scenario.expected_error(), native)),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    shipped()
        .iter()
        .chain(super::dtypes::shipped())
        .chain(super::dtypes::answered_shipped())
        .map(|(scenario, native)| row(scenario, *native))
        .collect()
}

/// The case a typed scenario is shipped as; a request outside the shipped set is candidate-only.
pub(in crate::correctness) fn seed_case(scenario: &RandpermScenario) -> SeedCase {
    let native = native_of(scenario).unwrap_or(NativeOutcome::NoAnalogue);
    let ledger = row(scenario, native);
    let name = scenario.name();

    let equivalence = match native {
        NativeOutcome::Agrees => EquivalenceKind::Direct,
        NativeOutcome::SameDistribution => EquivalenceKind::NativeContractOnly,
        _ => EquivalenceKind::WorkspaceDivergence,
    };

    SeedCase {
        case_id: format!("{FAMILY}-{name}-0"),
        family: FAMILY.to_string(),
        path: PATH.to_string(),
        contract: RandpermValidation::contract(),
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
        .chain(super::dtypes::shipped())
        .chain(super::dtypes::answered_shipped())
        .map(|(scenario, _)| seed_case(scenario))
        .collect()
}
