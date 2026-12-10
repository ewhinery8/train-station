//! Typed scans retain the primal dtype through native, oracle and invariance checks.

use crate::ValidationError;
use crate::correctness::execute::helpers::{
    SplitOutcome, dispatch_status, expected_error_row, split_outcome,
};
use crate::correctness::execute::{CheckRow, gradient_state};
use crate::correctness::oracle::{
    AccuracyReportBuilder, CanonicalKind, GradBaseline, OracleStatus, ScoreKind, run_invariance,
    typed_scan,
};
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome, SeedCase, compare_structure};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker, RunKind, WorkerOutcome};

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, mut reference) = workers;

    if case.gap {
        return Ok(crate::correctness::alias::gap_rows(case));
    }

    let (_, dtype) = typed_scan::family(&case.family).expect("typed scan");
    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let candidate_outcome = candidate.execute(&request)?;
    if case.expected_error {
        return expected_error(
            case,
            (&request, &candidate_outcome),
            reference.as_deref_mut().filter(|_| oracle),
        );
    }

    let actual = split_outcome(candidate_outcome)?;
    let native = reference
        .as_mut()
        .filter(|_| oracle)
        .map(|worker| split_outcome(worker.execute(&request)?))
        .transpose()?;

    let (output, gradients) = typed_scan::expected(case)?;
    let expected = std::slice::from_ref(&output);

    // Real seeds use F32/F64 on the wire; both workers cast to the output precision.
    // Keep the declared F64 cotangent bytes instead of sending unsupported half storage.
    let seed = case.seed_wide.as_ref().map(|seed| {
        EncodedTensor::new(
            output.shape().to_vec(),
            typed_scan::encode_values(seed, "f64"),
        )
    });

    let actual_vjp = seeded(candidate, &request, seed.as_ref())?;
    let native_vjp = reference
        .filter(|_| oracle)
        .map(|worker| seeded(worker, &request, seed.as_ref()))
        .transpose()?
        .flatten();

    let mut rows = Vec::new();
    for &kind in &case.checks {
        if kind == CheckKind::CanonicalInvariance {
            rows.push(invariance_row(
                candidate,
                (&actual, &request),
                actual_vjp.as_ref().zip(seed.as_ref()),
            )?);
            continue;
        }
        if kind == CheckKind::Dispatch {
            let (status, reason) = dispatch_status(case.force_path.as_ref(), &actual.paths);
            rows.push(
                CheckRow::new(kind, status, b"typed-scan dispatch\n".to_vec())
                    .with_reason(reason)
                    .with_paths(actual.paths.clone()),
            );
            continue;
        }

        let comparison = match kind {
            CheckKind::AccuracyOracle => {
                Some(typed_scan::compare(&actual.outputs, expected, dtype))
            }
            CheckKind::ForwardStructure => native
                .as_ref()
                .map(|native| compare_structure(&actual.outputs, &native.outputs)),
            CheckKind::ForwardValues => native
                .as_ref()
                .map(|native| typed_scan::compare(&actual.outputs, &native.outputs, dtype)),
            CheckKind::GradientOracle => actual_vjp
                .as_ref()
                .map(|actual| typed_scan::compare_gradients(&actual.grads, &gradients, dtype)),
            CheckKind::Vjp => {
                actual_vjp
                    .as_ref()
                    .zip(native_vjp.as_ref())
                    .map(|(actual, native)| {
                        typed_scan::compare_gradients(&actual.grads, &native.grads, dtype)
                    })
            }
            CheckKind::GradientState => actual_vjp.as_ref().map(|actual| {
                gradient_state::compare_state(&case.fixture, &actual.grads, &gradients)
            }),
            _ => unreachable!("typed scans declare only supported checks"),
        };
        rows.push(comparison_row(kind, comparison).with_paths(actual.paths.clone()));
    }
    Ok(rows)
}

fn seeded(
    worker: &mut IsolatedWorker,
    request: &CaseRequest,
    seed: Option<&EncodedTensor>,
) -> Result<Option<SplitOutcome>, ValidationError> {
    seed.map(|seed| {
        let request = request
            .clone()
            .with_run_kind(RunKind::Vjp)
            .with_seed(seed.clone());
        split_outcome(worker.execute(&request)?)
    })
    .transpose()
}

fn expected_error(
    case: &SeedCase,
    forward: (&CaseRequest, &WorkerOutcome),
    reference: Option<&mut IsolatedWorker>,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (request, actual) = forward;

    if let Some(reference) = reference {
        return Ok(vec![expected_error_row(
            case,
            actual,
            &reference.execute(request)?,
        )]);
    }

    Ok(vec![CheckRow::new(
        CheckKind::ExpectedError,
        CheckStatus::Inconclusive,
        b"reference unavailable\n".to_vec(),
    )])
}

fn invariance_row(
    candidate: &mut IsolatedWorker,
    forward: (&SplitOutcome, &CaseRequest),
    gradient: Option<(&SplitOutcome, &EncodedTensor)>,
) -> Result<CheckRow, ValidationError> {
    let (actual, request) = forward;

    let baseline = gradient.map(|(actual, seed)| GradBaseline {
        slots: &actual.grads,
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

    Ok(CheckRow::new(
        CheckKind::CanonicalInvariance,
        status(report.status()),
        format!(
            "typed-scan configs={} mismatches={} hardware_deferred={} ineligible={}\n",
            report.configs_compared(),
            report.bitwise_mismatches(),
            report.hardware_deferred(),
            report.ineligible(),
        )
        .into_bytes(),
    )
    .with_paths(report.matched_paths().to_vec())
    .with_reason(report.reason().map(str::to_string)))
}

fn status(status: OracleStatus) -> CheckStatus {
    match status {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    }
}

fn comparison_row(kind: CheckKind, comparison: Option<ComparisonOutcome>) -> CheckRow {
    let status = comparison
        .as_ref()
        .map_or(CheckStatus::Inconclusive, ComparisonOutcome::status);
    let reason = comparison
        .as_ref()
        .and_then(|comparison| comparison.reason().map(str::to_string))
        .or_else(|| {
            comparison
                .is_none()
                .then(|| "LibTorch reference unavailable".into())
        });

    let mut row = CheckRow::new(
        kind,
        status,
        b"typed-scan exact dyadic prefixes/Jacobians and declared IEEE carry classes\n".to_vec(),
    )
    .with_reason(reason.clone())
    .with_comparison(comparison);

    if matches!(kind, CheckKind::AccuracyOracle | CheckKind::GradientOracle) {
        row = row.with_accuracy(Some(
            AccuracyReportBuilder {
                status: match status {
                    CheckStatus::Pass => OracleStatus::Pass,
                    CheckStatus::Fail => OracleStatus::Fail,
                    _ => OracleStatus::Inconclusive,
                },
                score_kind: ScoreKind::ExactClass,
                canonical_kind: CanonicalKind::Canonical,
                max_ulp: None,
                ulp_histogram: None,
                bound_ratio_max: None,
                reason,
                exactness: "typed_scan_exact_dyadic_and_ieee",
            }
            .finish(),
        ));
    }
    row
}

#[cfg(test)]
mod tests;
