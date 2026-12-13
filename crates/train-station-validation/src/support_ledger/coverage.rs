//! Generated witnesses for supported rows, independent of the aggregated dtype cells.
//!
//! Keep dtype in the case's obligation identities rather than adding a base-dtype field to
//! `SeedCase`: mixed inputs, casts and constructors do not have one common input dtype.
//! This gate proves a runnable fixture exists; executed verdicts remain the validation
//! controller's responsibility.

use std::collections::BTreeMap;

use crate::ValidationError;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, SeedCase, seed_cases_for};

pub(super) fn require_seed_coverage(rows: &[LedgerRow]) -> Result<(), ValidationError> {
    // Shipping rows name their default paths. Forced copies are supplemental evidence,
    // and a host's available ISAs must not change whether the base witness exists.
    require_seed_coverage_with(rows, |family| seed_cases_for(family, false))
}

pub(super) fn require_seed_coverage_with(
    rows: &[LedgerRow],
    mut generate: impl FnMut(&str) -> Result<Vec<SeedCase>, ValidationError>,
) -> Result<(), ValidationError> {
    let mut families = BTreeMap::<&str, Vec<&LedgerRow>>::new();
    for row in rows {
        if row.kind() == ObligationKind::SupportedDomain {
            families.entry(row.family()).or_default().push(row);
        }
    }

    let mut missing = Vec::new();
    for (family, requirements) in families {
        let cases = generate(family).map_err(|error| {
            ValidationError::setup(format!(
                "cannot generate seed witnesses for {}: {}",
                requirements
                    .iter()
                    .map(|row| row.id())
                    .collect::<Vec<_>>()
                    .join(", "),
                error.message()
            ))
        })?;

        missing.extend(
            missing_rows(&requirements, &cases)
                .into_iter()
                .map(str::to_string),
        );
    }

    if missing.is_empty() {
        return Ok(());
    }
    Err(ValidationError::setup(format!(
        "supported rows have no generated seed witness: {}",
        missing.join(", ")
    )))
}

fn missing_rows<'a>(rows: &[&'a LedgerRow], cases: &[SeedCase]) -> Vec<&'a str> {
    rows.iter()
        .filter(|row| {
            row.kind() == ObligationKind::SupportedDomain
                && !cases.iter().any(|case| matches(row, case))
        })
        .map(|row| row.id())
        .collect()
}

pub(super) fn matches(row: &LedgerRow, case: &SeedCase) -> bool {
    let path = case
        .force_path
        .as_ref()
        .map_or(case.path.as_str(), |(name, _)| name.as_str());

    if case.gap
        || row.family() != case.family
        || row.path() != path
        || row.scenario() != case.scenario
    {
        return false;
    }

    // Typed joint executors exercise forward obligations inside their seeded VJP case.
    // As in run::matches_row, that forward invariance must be explicitly owned.
    let owns_forward = row.derivative_order() == 0
        && case.derivative_order == 1
        && case.checks.contains(&CheckKind::CanonicalInvariance)
        && case.obligation_ids.iter().any(|id| id == row.id());
    if row.derivative_order() != case.derivative_order && !owns_forward {
        return false;
    }

    case.obligation_ids.iter().any(|id| {
        let mut fields = id.split('/');
        fields.next() == Some(row.family())
            && fields.next() == Some(row.dtype())
            && fields.next() == Some(row.device())
    })
}
