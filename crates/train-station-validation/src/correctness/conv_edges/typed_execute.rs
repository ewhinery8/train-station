//! Typed convolution worker protocol, mathematical bounds and configuration invariance.
use super::{dtypes, typed_oracle};
use crate::correctness::execute::CheckRow;
use crate::correctness::oracle::{GradBaseline, OracleStatus, run_invariance};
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
            "typed convolution received timing outcome",
        )),
        WorkerOutcome::Completed { .. } => Err(ValidationError::setup(
            "typed convolution received a lifecycle proof",
        )),
    }
}

pub(in crate::correctness) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    native_available: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    if matches!(case.fixture.bases()[0].dtype(), "c64" | "c128") {
        return super::complex_execute::execute(workers, case, native_available);
    }
    let (candidate, reference) = workers;
    let reference = if native_available {
        Some(
            reference
                .ok_or_else(|| ValidationError::setup("typed convolution reference missing"))?,
        )
    } else {
        None
    };

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    if case.expected_error {
        return expected_error((candidate, reference), &request, case);
    }

    let targets = typed_oracle::targets(case)?;
    let dtype = crate::correctness::conv::dtype(case);

    if case.derivative_order != 0 {
        let bytes = if dtype == "f64" {
            dtypes::encode(dtype, case.seed_wide.as_deref().unwrap_or_default())
        } else {
            case.seed
                .as_deref()
                .unwrap_or_default()
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(targets.output_shape.clone(), bytes));
    }

    let actual = outcome(candidate.execute(&request)?)?;
    let native = if let Some(reference) = reference {
        Some(outcome(reference.execute(&request)?)?)
    } else {
        None
    };

    let forward = |outcome: &Outcome| {
        outcome.outputs.len() == 1
            && outcome.outputs[0].shape() == targets.output_shape
            && typed_oracle::accepts(dtype, &outcome.outputs[0], &targets.output)
    };
    let gradients =
        |outcome: &Outcome| typed_oracle::gradients_accept(case, &outcome.gradients, &targets);
    let native_gradient_check =
        native
            .as_ref()
            .filter(|_| case.derivative_order == 1)
            .map(|native| {
                (
                    gradients(native),
                    typed_oracle::native_gradients_accept(case, &native.gradients, &targets),
                )
            });

    let mut rows = Vec::new();
    for &kind in &case.checks {
        if kind == CheckKind::CanonicalInvariance {
            rows.push(invariance(candidate, &request, &actual)?);
            continue;
        }

        let passed = match kind {
            CheckKind::ForwardStructure => {
                actual.outputs.len() == 1
                    && actual.outputs[0].shape() == targets.output_shape
                    && native.as_ref().is_none_or(|native| {
                        native.outputs.len() == 1
                            && native.outputs[0].shape() == targets.output_shape
                    })
            }
            CheckKind::ForwardValues => forward(&actual) && native.as_ref().is_none_or(forward),
            CheckKind::AccuracyOracle => forward(&actual),
            CheckKind::Vjp => {
                gradients(&actual) && native_gradient_check.is_none_or(|(_, accepted)| accepted)
            }
            CheckKind::GradientOracle | CheckKind::GradientState => gradients(&actual),
            CheckKind::Dispatch => case.force_path.as_ref().is_none_or(|(name, version)| {
                actual
                    .paths
                    .iter()
                    .any(|path| path.name() == name && path.version() == version)
            }),
            _ => {
                return Err(ValidationError::setup(format!(
                    "unhandled typed convolution check {kind:?}"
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
            CheckRow::new(
                kind,
                status,
                evidence(dtype, &actual, (native.as_ref(), native_gradient_check)),
            )
            .with_paths(actual.paths.clone())
            .with_reason((!passed).then(|| {
                "typed convolution shape, slot, dispatch or mathematical bound mismatch".into()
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

    let report = run_invariance(
        candidate,
        &actual.outputs,
        request,
        request.operation_name(),
        if cfg!(feature = "parallel") { 4 } else { 1 },
        baseline,
    )?;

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

fn evidence(
    dtype: &str,
    actual: &Outcome,
    (native, native_check): (Option<&Outcome>, Option<(bool, bool)>),
) -> Vec<u8> {
    let native_original_bound = native_check.map(|(original, _)| original);
    let native_expectation = match native_check {
        Some((true, _)) => "original-mathematical-bound",
        Some((false, true)) => "normalized-native-expectation",
        Some((false, false)) => "failed-native-expectation",
        None => "not-applicable",
    };

    let raw_bitwise = native
        .map(|native| actual.outputs == native.outputs && actual.gradients == native.gradients);

    format!(
            "dtype={dtype} metric=double-double-convolution-bound native_original_bound={native_original_bound:?} native_expectation={native_expectation} candidate_native_raw_bitwise={raw_bitwise:?} candidate={:?} candidate_gradients={:?} reference={:?}\n",
            actual.outputs,
            actual.gradients,
            native.map(|native| (&native.outputs, &native.gradients))
    ).into_bytes()
}
