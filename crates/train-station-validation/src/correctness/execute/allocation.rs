//! Exact allocation/like oracle: empty allocation is checked only after complete overwrite.
use crate::ValidationError;
use crate::correctness::cases::allocation::{AllocationScenario, scenarios};
use crate::correctness::execute::helpers::{SplitOutcome, split_outcome};
use crate::correctness::execute::{CheckRow, SeedCase};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, IsolatedWorker};

fn scenario_of(case: &SeedCase) -> Result<AllocationScenario, ValidationError> {
    let scenario = scenarios()
        .into_iter()
        .find(|scenario| scenario.name() == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown allocation scenario"))?;
    let expected = scenario.case();
    if case.family != expected.family
        || case.contract != expected.contract
        || case.attributes != expected.attributes
        || case.fixture != expected.fixture
        || case.checks != expected.checks
        || case.derivative_order != 0
        || case.expected_error
        || case.expected_error_kind.is_some()
        || case.force_path.is_some()
        || case.gap
    {
        return Err(ValidationError::setup(
            "allocation case differs from scenario",
        ));
    }
    Ok(scenario)
}

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenario_of(case)?;
    let request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    let actual = split_outcome(candidate.execute(&request)?)?;
    let repeated = split_outcome(candidate.execute(&request)?)?;
    let native = if oracle && scenario.has_reference() {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
            .map(split_outcome)
            .transpose()?
    } else {
        None
    };

    Ok(rows(
        (case, scenario),
        (&actual, native.as_ref()),
        actual.outputs == repeated.outputs && actual.grads == repeated.grads,
    ))
}

fn rows(
    (case, scenario): (&SeedCase, AllocationScenario),
    (actual, native): (&SplitOutcome, Option<&SplitOutcome>),
    invariant: bool,
) -> Vec<CheckRow> {
    let exact = actual.outputs == [scenario.expected()] && actual.grads.is_empty();
    let native_holds =
        native.map(|native| native.outputs == actual.outputs && native.grads.is_empty());

    let evidence = format!(
        "{} independent_exact={exact} native={native_holds:?} invariant={invariant}; \
         empty payload overwritten before read; contiguous output (layout divergence)\n",
        scenario.name(),
    )
    .into_bytes();

    case.checks.iter().map(|&kind| {
        let verdict = if !exact {
            Some(false)
        } else if kind == CheckKind::ForwardValues && scenario.has_reference() {
            native_holds
        } else if kind == CheckKind::CanonicalInvariance {
            Some(invariant)
        } else {
            Some(true)
        };
        let status = match verdict {
            Some(true) => CheckStatus::Pass,
            Some(false) => CheckStatus::Fail,
            None => CheckStatus::Inconclusive,
        };
        let reason = match verdict {
            Some(false) => Some("allocation metadata, exact initialized bytes, detachment or invariance differs".into()),
            None => Some("LibTorch reference unavailable".into()),
            _ => None,
        };
        CheckRow::new(kind, status, evidence.clone())
            .with_paths(actual.paths.clone())
            .with_reason(reason)
    }).collect()
}

#[cfg(test)]
mod tests;
