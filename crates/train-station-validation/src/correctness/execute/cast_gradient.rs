//! Typed cast-gradient routing of the executor: the seeded VJP of an F16, BF16, F32, F64, C64 or C128 source's
//! cast runs on the candidate and is judged against the scenario's independent expectation. The reference
//! runs the same seeded request where the shim answers, and its outcome must stay in the
//! scenario's recorded native class (`Vjp` row).
use super::{CheckRow, SeedCase};
use crate::correctness::cast_gradient_typed::{
    CastGradientScenario, NativeClass, SCENARIO_PREFIX, named,
};
use crate::correctness::execute::wide::row;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{IsolatedWorker, PathId, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};

/// Whether the case is a typed cast-gradient case.
pub(super) fn routes(case: &SeedCase) -> bool {
    case.scenario.starts_with(SCENARIO_PREFIX)
}

/// The scenario a case carries; the case must be the one the scenario's own request describes.
pub(in crate::correctness) fn scenario_of(
    case: &SeedCase,
) -> Result<&'static CastGradientScenario, ValidationError> {
    let scenario = named(&case.scenario).ok_or_else(|| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            "unknown typed cast-gradient scenario",
        )
    })?;

    if case.attributes != scenario.attributes()
        || case.fixture.encode()? != scenario.fixture()?.encode()?
        || case.derivative_order != 1
        || case.force_path.is_some()
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "typed cast-gradient case does not match its scenario",
        ));
    }

    Ok(scenario)
}

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let scenario = scenario_of(case)?;
    let request = scenario.case_request(&case.case_id)?;
    let outcome = candidate.execute(&request)?;

    let native = match reference {
        Some(worker) if NativeClass::of(scenario).has_reference() => {
            Some(worker.execute(&request)?)
        }
        _ => None,
    };

    let mut checks = rows(case, scenario, (&outcome, native.as_ref()));
    force_half_vjp(candidate, (case, scenario), &mut checks)?;
    Ok(checks)
}

/// Force both directions of half VJPs without cloning the scenario's immutable seed case.
fn force_half_vjp(
    candidate: &mut IsolatedWorker,
    (case, scenario): (&SeedCase, &CastGradientScenario),
    checks: &mut [CheckRow],
) -> Result<(), ValidationError> {
    let source = scenario.source_dtype().name();
    if !matches!(
        (source, scenario.target()),
        ("f32", "f16" | "bf16") | ("f16" | "bf16", "f32")
    ) {
        return Ok(());
    }

    let tensors = case
        .fixture
        .import()
        .map_err(|error| ValidationError::setup(error.to_string()))?;
    let input = tensors[0].layout();
    let configs = crate::correctness::dtype_int::cast_configs(source, scenario.target(), input);
    for config in configs.into_iter().filter(|config| config.available) {
        // A view's forward source is strided while its cotangent is packed. Force the ISA
        // alone there, allowing each direction to bind its own legal traversal.
        if !input.is_contiguous() && config.configuration.is_some() {
            continue;
        }

        let request = scenario.case_request(&format!(
            "{}-{}-{:?}",
            case.case_id, config.name, config.configuration
        ))?;
        let request = match (config.configuration.as_deref(), config.workers) {
            (Some(schedule), Some(workers)) => {
                request.with_force_schedule((&config.name, &config.version), (schedule, workers))
            }
            _ => request.with_force_path(&config.name, &config.version),
        };

        let outcome = candidate.execute(&request)?;
        let judgement = scenario.judge(&outcome);
        let observed = input.numel() == 0
            || matches!(&outcome,
            WorkerOutcome::Checked { paths, .. }
                if paths.iter().any(|path| path.name() == config.name));

        for check in checks.iter_mut() {
            let verdict = match check.kind {
                CheckKind::GradientState => &judgement.state,
                CheckKind::GradientOracle => &judgement.values,
                _ => continue,
            };

            check.evidence.extend_from_slice(
                format!(
                    "forced={} schedule={:?} workers={:?} verdict={verdict:?}\n",
                    config.name, config.configuration, config.workers,
                )
                .as_bytes(),
            );

            if let Err(reason) = verdict {
                check.status = CheckStatus::Fail;
                check.reason = Some(format!("{}: {reason}", config.name));
            } else if !observed {
                check.status = CheckStatus::Fail;
                check.reason = Some(format!("{}: forced cast was not observed", config.name));
            }

            if let WorkerOutcome::Checked { paths, .. } = &outcome {
                for path in paths {
                    if !check.paths.contains(path) {
                        check.paths.push(path.clone());
                    }
                }
            }
        }
    }
    Ok(())
}

/// One row per check: the gradient state, the gradient values (or the refusal) and, on `Vjp`,
/// the native outcome against the scenario's recorded class (inconclusive without a reference).
pub(in crate::correctness) fn rows(
    case: &SeedCase,
    scenario: &CastGradientScenario,
    (outcome, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let judgement = scenario.judge(outcome);
    let paths: &[PathId] = match outcome {
        WorkerOutcome::Checked { paths, .. } => paths,
        _ => &[],
    };
    let class = NativeClass::of(scenario);
    let evidence = format!(
        "typed_cast_gradient={} class={class:?} state={:?} values={:?}\n",
        scenario.name(),
        judgement.state,
        judgement.values
    );

    case.checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                CheckKind::GradientState => judgement.state.clone(),
                CheckKind::GradientOracle => judgement.values.clone(),
                CheckKind::Vjp => native_verdict(scenario, class, native),
                _ => unreachable!("typed cast-gradient cases declare only these checks"),
            };
            let (status, reason) = match verdict {
                Ok(()) => (CheckStatus::Pass, None),
                Err(reason) if native.is_none() && kind == CheckKind::Vjp => {
                    (CheckStatus::Inconclusive, Some(reason))
                }
                Err(reason) => (CheckStatus::Fail, Some(reason)),
            };

            row(kind, status, reason, paths, &evidence)
        })
        .collect()
}

/// Whether the live native outcome is the scenario's recorded class; without a reference the
/// check cannot be judged.
fn native_verdict(
    scenario: &CastGradientScenario,
    class: NativeClass,
    native: Option<&WorkerOutcome>,
) -> Result<(), String> {
    let Some(native) = native else {
        return Err("reference oracle unavailable".to_string());
    };
    if class.holds(scenario, native) {
        return Ok(());
    }

    Err(format!(
        "native outcome differs from its recorded class {class:?}"
    ))
}
