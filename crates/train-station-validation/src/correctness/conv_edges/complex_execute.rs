//! Complex convolution/RMS worker protocol and real-coordinate mathematical bounds.
use super::{complex_cases, complex_oracle};
use crate::correctness::execute::CheckRow;
use crate::correctness::oracle::{
    ForceConfig, GradBaseline, OracleStatus, run_invariance, run_with_configs,
};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{
    CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, PathId, RunKind, WorkerOutcome,
};
use crate::{ValidationError, ValidationErrorKind};

struct Outcome {
    outputs: Vec<EncodedTensor>,
    gradients: Vec<GradSlot>,
    paths: Vec<PathId>,
}

fn outcome(value: WorkerOutcome) -> Result<Outcome, ValidationError> {
    match value {
        WorkerOutcome::Checked {
            outputs,
            grads,
            paths,
        } => Ok(Outcome {
            outputs,
            gradients: grads,
            paths,
        }),
        WorkerOutcome::Outputs(outputs) => Ok(Outcome {
            outputs,
            gradients: Vec::new(),
            paths: Vec::new(),
        }),
        WorkerOutcome::Failure { kind, message, .. } => Err(ValidationError::new(kind, message)),
        WorkerOutcome::Timed { .. } => Err(ValidationError::setup(
            "complex convolution/RMS received timing outcome",
        )),
        WorkerOutcome::Completed { .. } => Err(ValidationError::setup(
            "complex convolution/RMS received a lifecycle proof",
        )),
    }
}

pub(in crate::correctness) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    native_available: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let reference =
        if native_available {
            Some(reference.ok_or_else(|| {
                ValidationError::setup("complex convolution/RMS reference missing")
            })?)
        } else {
            None
        };

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );
    if let Some((name, version)) = &case.force_path {
        request = crate::correctness::training_paths::force_request(request, name, version);
    }

    if case.expected_error {
        return expected_error((candidate, reference), &request, case);
    }

    let targets = complex_oracle::targets(case)?;
    let dtype = case.fixture.bases()[0].dtype();

    if case.derivative_order != 0 {
        let bytes = complex_cases::encode(dtype, case.seed_wide.as_deref().unwrap_or_default());
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(targets.shape.clone(), bytes));
    }

    let actual = outcome(candidate.execute(&request)?)?;
    let native = if let Some(reference) = reference {
        Some(outcome(reference.execute(&request)?)?)
    } else {
        None
    };

    let forward = |outcome: &Outcome| {
        outcome.outputs.len() == 1
            && outcome.outputs[0].shape() == targets.shape
            && complex_oracle::accepts(dtype, &outcome.outputs[0], &targets.output)
    };
    let gradients =
        |outcome: &Outcome| complex_oracle::gradients_accept(case, &outcome.gradients, &targets);

    let mut rows = Vec::new();
    for &kind in &case.checks {
        if kind == CheckKind::CanonicalInvariance {
            rows.push(invariance(candidate, &request, &actual)?);
            continue;
        }

        let passed = match kind {
            CheckKind::ForwardStructure => {
                actual.outputs.len() == 1
                    && actual.outputs[0].shape() == targets.shape
                    && native.as_ref().is_none_or(|native| {
                        native.outputs.len() == 1 && native.outputs[0].shape() == targets.shape
                    })
            }
            CheckKind::ForwardValues => forward(&actual) && native.as_ref().is_none_or(forward),
            CheckKind::AccuracyOracle => forward(&actual),
            CheckKind::Vjp => gradients(&actual) && native.as_ref().is_none_or(gradients),
            CheckKind::GradientOracle | CheckKind::GradientState => gradients(&actual),
            CheckKind::Dispatch => case.force_path.as_ref().is_none_or(|(name, version)| {
                actual.paths.iter().any(|path| {
                    path.name() == name
                        && path.version() == version
                        && crate::correctness::training_paths::force_schedule(name).is_none_or(
                            |schedule| path.configuration() == schedule && path.workers() == 1,
                        )
                })
            }),
            _ => {
                return Err(ValidationError::setup(format!(
                    "unhandled complex convolution/RMS check {kind:?}"
                )));
            }
        };

        let needs_native = matches!(
            kind,
            CheckKind::ForwardStructure | CheckKind::ForwardValues | CheckKind::Vjp
        );

        let status = if !passed {
            CheckStatus::Fail
        } else if needs_native && native.is_none() {
            CheckStatus::Inconclusive
        } else {
            CheckStatus::Pass
        };

        rows.push(
            CheckRow::new(kind, status, evidence(dtype, &actual, native.as_ref()))
                .with_paths(actual.paths.clone())
                .with_reason((!passed).then(|| {
                    "complex convolution/RMS shape, slot, dispatch or mathematical bound mismatch".into()
                })),
        );
    }

    Ok(rows)
}

fn expected_error(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    request: &CaseRequest,
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let actual = candidate.execute(request)?;
    let native = if let Some(reference) = reference {
        Some(reference.execute(request)?)
    } else {
        None
    };

    let correct = |outcome: &WorkerOutcome| matches!(outcome, WorkerOutcome::Failure { kind: ValidationErrorKind::Operation, operation_kind: Some(kind), .. } if *kind == case.expected_error_kind.unwrap_or(train_station::ErrorKind::Shape));
    let status = if !correct(&actual) || native.as_ref().is_some_and(|native| !correct(native)) {
        CheckStatus::Fail
    } else if native.is_none() {
        CheckStatus::Inconclusive
    } else {
        CheckStatus::Pass
    };

    Ok(vec![CheckRow::new(
        CheckKind::ExpectedError,
        status,
        format!("candidate={actual:?}\nreference={native:?}\n").into_bytes(),
    )])
}

fn invariance(
    candidate: &mut IsolatedWorker,
    request: &CaseRequest,
    actual: &Outcome,
) -> Result<CheckRow, ValidationError> {
    let baseline = request.seed().map(|seed| GradBaseline {
        slots: &actual.gradients,
        seed,
    });

    let report = if request.operation_name() == "rms_norm" {
        // These are this operation's public configuration identities; whole rows
        // are indivisible, so an empty or tiny fixture cannot force a larger team.
        let fixture = crate::Fixture::decode(request.fixture())?;
        let shape = fixture.tensors()[0].shape();
        let rank = crate::contract::NormalizationWords::decode(request.attributes())?.0[0] as usize;
        let extent: usize = shape[shape.len() - rank..].iter().product();
        let count: usize = shape.iter().product();
        let rows = if count == 0 { 0 } else { count / extent };
        let limit = if cfg!(feature = "parallel") { 4 } else { 1 };

        let mut configs = Vec::new();
        for path in crate::correctness::cases_catalog::registered_complex_kernel_paths("rms_norm")?
        {
            if !crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()) {
                configs.push(ForceConfig::path(&path.name, &path.version, false));
                continue;
            }

            for (name, workers) in [
                ("rms-complex-serial", 1),
                ("rms-complex-team2", 2),
                ("rms-complex-team4", 4),
            ] {
                if workers <= limit && (workers == 1 || workers as usize <= rows) {
                    configs.push(ForceConfig::scheduled(
                        &path.name,
                        &path.version,
                        (name.into(), workers),
                    ));
                }
            }
        }

        run_with_configs(candidate, &actual.outputs, request, configs, baseline)?
    } else {
        run_invariance(
            candidate,
            &actual.outputs,
            request,
            request.operation_name(),
            if cfg!(feature = "parallel") { 4 } else { 1 },
            baseline,
        )?
    };

    let status = match report.status() {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    };

    Ok(CheckRow::new(
        CheckKind::CanonicalInvariance,
        status,
        format!(
            "configs={} mismatches={} hardware_deferred={} ineligible={}\n",
            report.configs_compared(),
            report.bitwise_mismatches(),
            report.hardware_deferred(),
            report.ineligible()
        )
        .into_bytes(),
    )
    .with_paths(report.matched_paths().to_vec())
    .with_reason(report.reason().map(str::to_string)))
}

fn evidence(dtype: &str, actual: &Outcome, native: Option<&Outcome>) -> Vec<u8> {
    format!(
            "dtype={dtype} metric=complex-real-coordinate-bound candidate={:?} candidate_gradients={:?} reference={:?}\n",
            actual.outputs,
            actual.gradients,
            native.map(|native| (&native.outputs, &native.gradients))
    ).into_bytes()
}

#[cfg(test)]
mod tests;
