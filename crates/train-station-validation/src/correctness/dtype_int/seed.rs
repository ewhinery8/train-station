//! Seed cases of the integer matrix: one case per scenario, carrying its fixture, call
//! attributes, ledger row and checks.

use super::{
    Expect, ObligationKind, Scenario, contract_of, ledger_path, ledger_row, operand, scenarios,
};
use crate::ValidationError;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::SeedCase;

/// Seed cases of an integer family (forced-path copies are added by `seed_cases_for`).
pub(in crate::correctness) fn family_cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases: Vec<SeedCase> = scenarios(family)
        .iter()
        .map(|scenario| seed_case(family, scenario))
        .collect::<Result<_, _>>()?;
    cases.extend(crate::correctness::cases::join_typed::cases(family));

    Ok(cases)
}

/// The seed case of one scenario of an integer family.
pub(super) fn seed_case(family: &str, scenario: &Scenario) -> Result<SeedCase, ValidationError> {
    let contract =
        contract_of(family).ok_or_else(|| ValidationError::setup("not an integer family"))?;
    let fixture = operand::fixture(&scenario.operands)?;
    let error_kind = match scenario.expect {
        Expect::Error { kind, .. } => Some(kind),
        Expect::Value { .. } => None,
    };

    Ok(SeedCase {
        case_id: format!("{family}-{}-{}", scenario.dtype, scenario.name),
        family: family.to_string(),
        path: ledger_path(family),
        contract,
        fixture,
        attributes: scenario.attributes.clone(),
        scenario: scenario.name.clone(),
        obligation_ids: vec![ledger_row(family, scenario).id().to_string()],
        derivative_order: 0,
        expected_error: error_kind.is_some(),
        expected_error_kind: error_kind,
        seed: None,
        seed_wide: None,
        force_path: None,
        checks: scenario.checks().to_vec(),
        equivalence: if scenario.kind == ObligationKind::WorkspaceDivergence {
            EquivalenceKind::WorkspaceDivergence.as_str()
        } else if scenario.reference {
            EquivalenceKind::Direct.as_str()
        } else {
            EquivalenceKind::NativeContractOnly.as_str()
        },
        gap: false,
    })
}
