//! Typed `randperm` routing of the construction executor.
use super::{CheckRow, SeedCase};
use crate::correctness::arange_typed::native_check;
use crate::correctness::execute::construction::class_rows;
use crate::correctness::randperm_typed::{RandpermScenario, native_of};
use crate::worker::{IsolatedWorker, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};

pub(super) use crate::correctness::randperm_typed::SCENARIO_PREFIX;

/// Runs a typed `randperm` case on the candidate and judges its bytes or error kind against the
/// exact permutation oracle; with a reference it also checks that the native shuffle's answer is
/// still the class recorded for the scenario.
pub(super) fn execute_randperm(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = randperm_scenario(case)?;
    let mut request = scenario.case_request(&case.case_id)?;

    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let outcome = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(randperm_rows(case, &scenario, (&outcome, native.as_ref())))
}

/// The scenario a typed randperm case carries; the case must be the one its own wire and the
/// oracle describe.
pub(super) fn randperm_scenario(case: &SeedCase) -> Result<RandpermScenario, ValidationError> {
    let scenario = RandpermScenario::decode(&case.attributes)?;
    if scenario.name() != case.scenario
        || scenario.expected_error() != case.expected_error_kind
        || case.expected_error != scenario.expected_error().is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed randperm case does not match its request and oracle outcome",
        ));
    }

    Ok(scenario)
}

/// One row per check: the candidate against the exact oracle (bytes or error kind) and, on the
/// check that carries the native comparison, the recorded native class.
pub(super) fn randperm_rows(
    case: &SeedCase,
    scenario: &RandpermScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(outcome);
    let recorded = native_of(scenario);
    let native_holds = match (recorded, native) {
        (Some(class), Some(native)) => Some(scenario.native_holds(class, native)),
        _ => None,
    };
    let evidence = format!(
        "typed_randperm={} oracle_exact={valid} native_class={recorded:?} native_holds={native_holds:?}\n",
        scenario.name(),
    );

    class_rows(
        (case, &evidence),
        (outcome, valid),
        (
            recorded.and_then(|class| native_check(scenario.expected_error(), class)),
            native_holds,
        ),
    )
}
