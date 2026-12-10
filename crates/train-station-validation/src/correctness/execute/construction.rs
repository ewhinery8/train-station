//! Construction checks use one independent contract judge; RNG algorithms intentionally differ.
use super::construction_randint::execute_randint;
use super::{CheckRow, SeedCase};
use crate::contract::TypedArange;
use crate::correctness::arange_typed::{ArangeScenario, SCENARIO_PREFIX, native_check, native_of};
use crate::correctness::execute::construction_randperm::{
    SCENARIO_PREFIX as RANDPERM_PREFIX, execute_randperm,
};
use crate::correctness::execute::helpers::dispatch_status;
use crate::correctness::execute::wide::row;
use crate::correctness::linspace_typed::{
    LinspaceScenario, SCENARIO_PREFIX as LINSPACE_PREFIX, native_of as linspace_native_of,
};
use crate::correctness::normal_typed::{
    NormalScenario, SCENARIO_PREFIX as NORMAL_PREFIX, native_of as normal_native_of,
};
use crate::correctness::randint_typed::SCENARIO_PREFIX as RANDINT_PREFIX;
use crate::correctness::uniform_typed::{
    SCENARIO_PREFIX as UNIFORM_PREFIX, UniformScenario, native_of as uniform_native_of,
};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{IsolatedWorker, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};
pub(super) fn execute(
    (candidate, mut reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    if case.scenario.starts_with("uniform_complex_") || case.scenario.starts_with("normal_complex_")
    {
        return crate::correctness::complex_sampler::execute((candidate, reference), case, oracle);
    }

    if case
        .scenario
        .starts_with(crate::correctness::linspace_typed::extended::PREFIX)
    {
        return super::construction_linspace_extended::execute(
            (candidate, reference),
            case,
            oracle,
        );
    }

    if ["uniform_real_", "normal_real_", "linspace_real_"]
        .iter()
        .any(|prefix| case.scenario.starts_with(prefix))
    {
        return crate::correctness::uniform_typed::real_execute::execute(
            (candidate, reference),
            case,
            oracle,
        );
    }

    if case.contract.semantic_version() == "typed-1.0.0"
        && matches!(case.family.as_str(), "ones" | "full" | "fill")
    {
        return super::construction_constant::execute((candidate, reference), case, oracle);
    }

    // Typed scenarios carry more than a count, so they bypass the count-parsing path below.
    if case.scenario.starts_with(SCENARIO_PREFIX) {
        return execute_typed((candidate, reference), case, oracle);
    }

    if case.scenario.starts_with(LINSPACE_PREFIX) {
        return execute_linspace((candidate, reference), case, oracle);
    }

    if case.scenario.starts_with(UNIFORM_PREFIX) {
        return execute_uniform((candidate, reference), case, oracle);
    }

    if case.scenario.starts_with(NORMAL_PREFIX) {
        return execute_normal((candidate, reference), case, oracle);
    }

    if case.scenario.starts_with(RANDINT_PREFIX) {
        return execute_randint((candidate, reference), case, oracle);
    }

    if case.scenario.starts_with(RANDPERM_PREFIX) {
        return execute_randperm((candidate, reference), case, oracle);
    }

    let count = case
        .scenario
        .strip_prefix("construction_")
        .expect("construction scenario")
        .parse::<u64>()
        .expect("fixed count");

    let mut request = crate::correctness::construction::request(&case.family, count, 1);
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let actual = candidate.execute(&request)?;
    let native = if oracle {
        Some(
            reference
                .as_mut()
                .expect("available reference")
                .execute(&request)?,
        )
    } else {
        None
    };

    let paths = match &actual {
        WorkerOutcome::Checked { paths, .. } => paths.as_slice(),
        _ => &[],
    };

    let valid = crate::correctness::construction::judge(&case.family, count as usize, &actual);
    let evidence = format!(
        "constructor={} count={} candidate_contract={} native_contract={:?}; native_contract_only: independent RNG algorithms\n",
        case.family,
        count,
        valid,
        native
            .as_ref()
            .map(|outcome| crate::correctness::construction::judge(
                &case.family,
                count as usize,
                outcome
            ))
    );

    Ok(case
        .checks
        .iter()
        .map(|&kind| {
            let (status, reason) = if kind == CheckKind::Dispatch {
                dispatch_status(case.force_path.as_ref(), paths)
            } else if kind == CheckKind::ForwardValues {
                match &native {
                    Some(native) => (
                        if valid
                            && crate::correctness::construction::judge(
                                &case.family,
                                count as usize,
                                native,
                            )
                        {
                            CheckStatus::Pass
                        } else {
                            CheckStatus::Fail
                        },
                        None,
                    ),
                    None => (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".into()),
                    ),
                }
            } else {
                (
                    if valid {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Fail
                    },
                    None,
                )
            };
            row(kind, status, reason, paths, &evidence)
        })
        .collect())
}

/// Runs a typed `arange` case on the candidate and judges it against the exact oracle; with a
/// reference it also checks that the native `at::arange` answer is still the class recorded for
/// the scenario. The case must be the scenario its own name states.
fn execute_typed(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = typed_scenario(case)?;
    let mut request = scenario.case_request(&case.case_id)?;
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let outcome = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(typed_rows(case, &scenario, (&outcome, native.as_ref())))
}

pub(super) fn typed_scenario(case: &SeedCase) -> Result<ArangeScenario, ValidationError> {
    let scenario = ArangeScenario::new(TypedArange::decode(&case.attributes)?)?;

    if scenario.name() != case.scenario
        || scenario.expected_error() != case.expected_error_kind
        || case.expected_error != scenario.expected_error().is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed arange case does not match its request and oracle outcome",
        ));
    }

    Ok(scenario)
}

/// One row per check: the candidate against the exact oracle everywhere, and on the check that
/// carries the native comparison also the recorded native class (inconclusive without a
/// reference run).
pub(super) fn typed_rows(
    case: &SeedCase,
    scenario: &ArangeScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(outcome);
    let recorded = native_of(scenario);
    let native_holds = match (recorded, native) {
        (Some(class), Some(native)) => Some(class.holds(&scenario.expected, native)),
        _ => None,
    };
    let evidence = format!(
        "typed_arange={} oracle_exact={valid} native_class={recorded:?} native_holds={native_holds:?}\n",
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

/// One row per check: dispatch from the paths the candidate took, a failure where the candidate
/// differs from the exact oracle, and on the native-carrying check the recorded class
/// (`native_holds`; inconclusive when no reference ran).
pub(super) fn class_rows(
    (case, evidence): (&SeedCase, &str),
    (outcome, valid): (&WorkerOutcome, bool),
    (native_kind, native_holds): (Option<CheckKind>, Option<bool>),
) -> Vec<CheckRow> {
    let paths = match outcome {
        WorkerOutcome::Checked { paths, .. } => paths.as_slice(),
        _ => &[],
    };

    case.checks
        .iter()
        .map(|&kind| {
            let (status, reason) = match kind {
                CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), paths),
                _ if !valid => (
                    CheckStatus::Fail,
                    Some("candidate outcome differs from the exact oracle".to_string()),
                ),
                _ if Some(kind) == native_kind => match native_holds {
                    Some(true) => (CheckStatus::Pass, None),
                    Some(false) => (
                        CheckStatus::Fail,
                        Some("native outcome differs from its recorded class".to_string()),
                    ),
                    None => (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".to_string()),
                    ),
                },
                _ => (CheckStatus::Pass, None),
            };

            row(kind, status, reason, paths, evidence)
        })
        .collect()
}

/// Runs a typed `linspace` case on the candidate and judges its bytes or error kind against the
/// exact oracle; with a reference it also checks that the native `at::linspace` answer is still
/// the class recorded for the scenario.
fn execute_linspace(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = linspace_scenario(case)?;
    let mut request = scenario.case_request(&case.case_id)?;
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let outcome = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(linspace_rows(case, &scenario, (&outcome, native.as_ref())))
}

/// The scenario a typed linspace case carries; the case must be the one its own wire and the
/// oracle describe.
pub(super) fn linspace_scenario(case: &SeedCase) -> Result<LinspaceScenario, ValidationError> {
    let scenario = LinspaceScenario::decode(&case.attributes)?;

    if scenario.name() != case.scenario
        || scenario.expected_error() != case.expected_error_kind
        || case.expected_error != scenario.expected_error().is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed linspace case does not match its request and oracle outcome",
        ));
    }

    Ok(scenario)
}

/// One row per check: the candidate against the exact oracle (bits or error kind) and, on the
/// check that carries the native comparison, the recorded native class.
pub(super) fn linspace_rows(
    case: &SeedCase,
    scenario: &LinspaceScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(outcome);
    let recorded = linspace_native_of(scenario);
    let native_holds = match (recorded, native) {
        (Some(class), Some(native)) => Some(class.holds(&scenario.expected, native)),
        _ => None,
    };
    let evidence = format!(
        "typed_linspace={} oracle_exact={valid} native_class={recorded:?} native_holds={native_holds:?}\n",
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

/// Runs a typed `uniform` case on the candidate and judges its bytes or error kind against the
/// exact stream oracle; with a reference it also checks that the native sampler's answer is
/// still the class recorded for the scenario.
fn execute_uniform(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = uniform_scenario(case)?;
    let mut request = scenario.case_request(&case.case_id)?;
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let outcome = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(uniform_rows(case, &scenario, (&outcome, native.as_ref())))
}

/// The scenario a typed uniform case carries; the case must be the one its own wire and the
/// oracle describe.
pub(super) fn uniform_scenario(case: &SeedCase) -> Result<UniformScenario, ValidationError> {
    let scenario = UniformScenario::decode(&case.attributes)?;

    if scenario.name() != case.scenario
        || scenario.expected_error() != case.expected_error_kind
        || case.expected_error != scenario.expected_error().is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed uniform case does not match its request and oracle outcome",
        ));
    }

    Ok(scenario)
}

/// One row per check: the candidate against the exact oracle (bits or error kind) and, on the
/// check that carries the native comparison, the recorded native class.
pub(super) fn uniform_rows(
    case: &SeedCase,
    scenario: &UniformScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(outcome);
    let recorded = uniform_native_of(scenario);
    let native_holds = match (recorded, native) {
        (Some(class), Some(native)) => Some(scenario.native_holds(class, native)),
        _ => None,
    };
    let evidence = format!(
        "typed_uniform={} oracle_exact={valid} native_class={recorded:?} native_holds={native_holds:?}\n",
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

/// Runs a typed `normal` case on the candidate and judges its bytes or error kind against the
/// exact stream oracle (one target/libm build); with a reference it also checks that the native
/// sampler's answer is still the class recorded for the scenario.
fn execute_normal(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = normal_scenario(case)?;
    let mut request = scenario.case_request(&case.case_id)?;
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let outcome = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(normal_rows(case, &scenario, (&outcome, native.as_ref())))
}

/// The scenario a typed normal case carries; the case must be the one its own wire and the
/// oracle describe.
pub(super) fn normal_scenario(case: &SeedCase) -> Result<NormalScenario, ValidationError> {
    let scenario = NormalScenario::decode(&case.attributes)?;

    if scenario.name() != case.scenario
        || scenario.expected_error() != case.expected_error_kind
        || case.expected_error != scenario.expected_error().is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed normal case does not match its request and oracle outcome",
        ));
    }

    Ok(scenario)
}

/// One row per check: the candidate against the exact oracle (bits or error kind) and, on the
/// check that carries the native comparison, the recorded native class.
pub(super) fn normal_rows(
    case: &SeedCase,
    scenario: &NormalScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(outcome);
    let recorded = normal_native_of(scenario);
    let native_holds = match (recorded, native) {
        (Some(class), Some(native)) => Some(scenario.native_holds(class, native)),
        _ => None,
    };
    let evidence = format!(
        "typed_normal={} oracle_exact={valid} native_class={recorded:?} native_holds={native_holds:?}\n",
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
