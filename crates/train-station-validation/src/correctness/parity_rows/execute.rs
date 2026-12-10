//! Parity rows require current worker execution, independent values and real paths.

use crate::correctness::execute::CheckRow;
use crate::correctness::oracle::{
    ForceConfig, GradBaseline, InvarianceReport, OracleStatus, run_with_configs,
};
use crate::correctness::parity_rows::fixtures::scenarios;
use crate::correctness::parity_rows::scenario::Scenario;
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{
    CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, PathId, RunKind, WorkerOutcome,
};
use crate::{ValidationError, ValidationErrorKind};

struct Observed {
    outputs: Vec<EncodedTensor>,
    gradients: Vec<GradSlot>,
    paths: Vec<PathId>,
}

enum ReferenceObservation {
    Values(Observed),
    Refusal(String),
}

fn reference_observation(
    scenario: &Scenario,
    outcome: WorkerOutcome,
) -> Result<ReferenceObservation, ValidationError> {
    if scenario.native_refusal().is_some() {
        return match outcome {
            WorkerOutcome::Failure {
                kind: ValidationErrorKind::Operation,
                operation_kind: Some(train_station::ErrorKind::Shape),
                message,
                ..
            } if scenario.accepts_native_refusal(&message) => {
                Ok(ReferenceObservation::Refusal(message))
            }
            other => Err(ValidationError::setup(format!(
                "pinned integer dilated-convolution refusal required: {other:?}"
            ))),
        };
    }

    observed(outcome).map(ReferenceObservation::Values)
}

fn observed(outcome: WorkerOutcome) -> Result<Observed, ValidationError> {
    match outcome {
        WorkerOutcome::Outputs(outputs) => Ok(Observed {
            outputs,
            gradients: Vec::new(),
            paths: Vec::new(),
        }),
        WorkerOutcome::Checked {
            outputs,
            grads,
            paths,
        } => Ok(Observed {
            outputs,
            gradients: grads,
            paths,
        }),
        other => Err(ValidationError::setup(format!(
            "parity row value outcome required: {other:?}"
        ))),
    }
}

pub(in crate::correctness) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.case().case_id == case.case_id)
        .ok_or_else(|| ValidationError::setup("unknown parity row"))?;
    let intended = scenario.case();

    if case.fixture != intended.fixture
        || case.contract != intended.contract
        || case.attributes != intended.attributes
        || case.path != intended.path
        || case.scenario != intended.scenario
        || case.obligation_ids != intended.obligation_ids
        || case.derivative_order != intended.derivative_order
        || case.checks != intended.checks
        || case.equivalence != intended.equivalence
        || case.force_path.is_some()
        || case.expected_error
        || case.gap
        || case.seed.is_some()
        || case.seed_wide.is_some()
    {
        return Err(ValidationError::setup(
            "parity row case differs from its independent fixture",
        ));
    }

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    let seed = scenario.seed();
    if scenario.gradient {
        request = request.with_run_kind(RunKind::Vjp).with_seed(seed.clone());
    }

    let actual = observed(candidate.execute(&request)?)?;
    let native = if oracle {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
            .map(|outcome| reference_observation(&scenario, outcome))
            .transpose()?
    } else {
        None
    };

    let configs = vec![ForceConfig::path(&scenario.kernel(), "1.0.0", true)];
    let invariance = run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        configs,
        scenario.gradient.then_some(GradBaseline {
            slots: &actual.gradients,
            seed: &seed,
        }),
    )?;

    Ok(rows((case, &scenario), (actual, native), invariance))
}

fn rows(
    (case, scenario): (&SeedCase, &Scenario),
    (actual, native): (Observed, Option<ReferenceObservation>),
    invariance: InvarianceReport,
) -> Vec<CheckRow> {
    let expected = scenario.expected();
    let independent = actual.outputs == [expected.clone()];
    let gradient = !scenario.gradient || scenario.accepts_gradients(&actual.gradients);

    let (native, refusal) = match &native {
        Some(ReferenceObservation::Values(values)) => (Some(values), None),
        Some(ReferenceObservation::Refusal(message)) => (None, Some(message.as_str())),
        None => (None, None),
    };

    let native_forward = native.map(|native| independent && native.outputs == [expected.clone()]);
    let native_gradient =
        native.map(|native| gradient && scenario.accepts_gradients(&native.gradients));

    let structure = matches!(actual.outputs.as_slice(), [output] if output.shape() == expected.shape() && output.bytes().len() == expected.bytes().len());
    let dispatched = actual
        .paths
        .iter()
        .any(|path| path.name() == scenario.kernel() && path.version() == "1.0.0");

    let evidence = format!("parity_row={} dtype={} order={} source_kernel={} independent={independent} gradient={gradient} native_forward={native_forward:?} native_gradient={native_gradient:?} native_refusal={refusal:?} forced_configs={} bitwise_mismatches={}\n", scenario.family, scenario.dtype, case.derivative_order, scenario.kernel(), invariance.configs_compared(), invariance.bitwise_mismatches()).into_bytes();

    case.checks
        .iter()
        .map(|&kind| {
            let valid = match kind {
                CheckKind::ForwardStructure => Some(structure),
                CheckKind::ForwardValues => native_forward,
                CheckKind::AccuracyOracle => Some(independent),
                // This case owner checks the native refusal after a successful candidate call.
                CheckKind::ExpectedError => refusal.map(|_| true),
                CheckKind::Vjp => {
                    native_gradient.map(|valid| valid && native_forward == Some(true))
                }
                CheckKind::GradientState | CheckKind::GradientOracle => Some(gradient),
                CheckKind::Dispatch => Some(dispatched),
                CheckKind::CanonicalInvariance => Some(
                    invariance.configs_compared() > 0 && invariance.status() == OracleStatus::Pass,
                ),
                _ => unreachable!("parity row checks"),
            };

            let status = match valid {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };

            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason((status != CheckStatus::Pass).then(|| {
                    format!(
                        "parity row {} {} native/oracle/path/configuration gate",
                        scenario.family, scenario.dtype
                    )
                }))
        })
        .collect()
}

pub(in crate::correctness) fn routes(case: &SeedCase) -> bool {
    case.path == "s17_90" && matches!(case.scenario.as_str(), "answered" | "shape_dilation")
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    scenarios(family)
        .into_iter()
        .map(|scenario| scenario.case())
        .collect()
}

pub(in crate::correctness) fn seed_for(case: &SeedCase) -> Option<EncodedTensor> {
    if !routes(case) || case.derivative_order != 1 {
        return None;
    }

    scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.case().case_id == case.case_id)
        .map(|scenario| scenario.seed())
}

#[cfg(test)]
mod tests;
