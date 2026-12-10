//! The typed `randint` construction check: the candidate against the exact integer stream oracle.

use super::construction::class_rows;
use super::{CheckRow, SeedCase};
use crate::correctness::arange_typed::native_check;
use crate::correctness::randint_typed::{RandintScenario, native_of as randint_native_of};
use crate::worker::{IsolatedWorker, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};

/// Runs a typed `randint` case on the candidate and judges its bytes or error kind against the
/// exact integer stream oracle; with a reference it also checks that the native sampler's answer
/// is still the class recorded for the scenario.
pub(super) fn execute_randint(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = randint_scenario(case)?;
    let mut request = scenario.case_request(&case.case_id)?;

    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let outcome = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(randint_rows(case, &scenario, (&outcome, native.as_ref())))
}

/// The scenario a typed randint case carries; the case must be the one its own wire and the
/// oracle describe.
pub(super) fn randint_scenario(case: &SeedCase) -> Result<RandintScenario, ValidationError> {
    let scenario = RandintScenario::decode(&case.attributes)?;
    if scenario.name() != case.scenario
        || scenario.expected_error() != case.expected_error_kind
        || case.expected_error != scenario.expected_error().is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed randint case does not match its request and oracle outcome",
        ));
    }

    Ok(scenario)
}

/// One row per check: the candidate against the exact oracle (bytes or error kind) and, on the
/// check that carries the native comparison, the recorded native class.
pub(super) fn randint_rows(
    case: &SeedCase,
    scenario: &RandintScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(outcome);
    let recorded = randint_native_of(scenario);
    let native_holds = match (recorded, native) {
        (Some(class), Some(native)) => Some(scenario.native_holds(class, native)),
        _ => None,
    };
    let evidence = format!(
        "typed_randint={} oracle_exact={valid} native_class={recorded:?} native_holds={native_holds:?}\n",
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
