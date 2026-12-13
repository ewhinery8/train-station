//! Typed constant construction and snapshot fill: exact encoded values and defined-zero VJPs.

use crate::ValidationError;
use crate::correctness::construction::{ConstantScenario, constant_scenarios};
use crate::correctness::execute::helpers::{SplitOutcome, split_outcome};
use crate::correctness::execute::{CheckRow, SeedCase};
use crate::correctness::oracle::{ForceConfig, GradBaseline, OracleStatus, run_with_configs};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, GradSlot, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenario_of(case)?;
    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if scenario.gradient {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(scenario.seed());
    }

    let actual = split_outcome(candidate.execute(&request)?)?;

    let native = if oracle && scenario.has_reference() {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
            .map(split_outcome)
            .transpose()?
    } else {
        None
    };

    let invariant = if scenario.family == "fill" {
        let seed = scenario.seed();
        run_with_configs(
            candidate,
            &actual.outputs,
            &request,
            vec![ForceConfig::path("fill_cpu_scalar", "1.0.0", true)],
            scenario.gradient.then_some(GradBaseline {
                slots: &actual.grads,
                seed: &seed,
            }),
        )?
        .status()
            == OracleStatus::Pass
    } else {
        // Eager constructors have no registry kernel or alternate schedule to force.
        let repeated = split_outcome(candidate.execute(&request)?)?;
        actual.outputs == repeated.outputs && actual.grads == repeated.grads
    };

    Ok(rows(
        (case, &scenario),
        (&actual, native.as_ref()),
        invariant,
    ))
}

fn scenario_of(case: &SeedCase) -> Result<ConstantScenario, ValidationError> {
    let scenario = constant_scenarios()
        .into_iter()
        .find(|scenario| scenario.name() == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown typed constant scenario"))?;

    if scenario.family != case.family
        || scenario.attributes() != case.attributes
        || scenario.fixture() != case.fixture
        || scenario.row().checks() != case.checks
        || case.derivative_order != u32::from(scenario.gradient)
        || case.contract.name() != scenario.family
        || case.contract.semantic_version() != "typed-1.0.0"
        || case.expected_error
        || case.expected_error_kind.is_some()
        || case.force_path.is_some()
        || case.gap
    {
        return Err(ValidationError::setup(
            "typed constant case differs from its scenario",
        ));
    }

    Ok(scenario)
}

fn rows(
    (case, scenario): (&SeedCase, &ConstantScenario),
    (actual, native): (&SplitOutcome, Option<&SplitOutcome>),
    invariant: bool,
) -> Vec<CheckRow> {
    let forward = matches!(actual.outputs.as_slice(), [output] if scenario.judge(output));
    let gradient =
        !scenario.gradient || actual.grads == [GradSlot::Defined(scenario.expected_gradient())];

    let independent = forward && gradient;
    let native_holds = native.map(|native| {
        native.outputs == actual.outputs && (!scenario.gradient || native.grads == actual.grads)
    });

    let evidence = format!(
        "{} exact_forward={forward} defined_zero_vjp={gradient} native={native_holds:?} native_representable={} invariant={invariant}\n",
        scenario.name(), scenario.has_reference(),
    ).into_bytes();

    case.checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                _ if !independent => Some(false),
                CheckKind::ForwardValues | CheckKind::Vjp if scenario.has_reference() => {
                    native_holds
                }
                CheckKind::CanonicalInvariance => Some(invariant),
                _ => Some(true),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason(match verdict {
                    Some(false) => {
                        Some("constant shape, bytes, defined zero VJP or invariance differs".into())
                    }
                    None => Some("LibTorch reference unavailable".into()),
                    _ => None,
                })
        })
        .collect()
}

#[cfg(test)]
mod tests;
