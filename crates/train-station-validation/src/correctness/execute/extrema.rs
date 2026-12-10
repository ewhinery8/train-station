//! Typed extrema keep F64 values and native I64 indices intact through every comparison.

use crate::ValidationError;
use crate::correctness::execute::helpers::{
    SplitOutcome, dispatch_status, expected_error_row, split_outcome,
};
use crate::correctness::execute::{CheckRow, gradient_state};
use crate::correctness::oracle::{
    AccuracyReportBuilder, CanonicalKind, GradBaseline, OracleStatus, ScoreKind, extrema,
    run_invariance,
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

    let (operation, dtype) = extrema::family(&case.family).expect("typed extrema");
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

    let (outputs, gradients) = extrema::expected_outputs(case)?;
    // Values come in the stored dtype; indices are native I64, also as the second output.
    let output_dtypes: Vec<&str> = if operation.starts_with("arg") {
        vec!["i64"]
    } else if outputs.len() == 2 {
        vec![dtype, "i64"]
    } else {
        vec![dtype]
    };
    let expected = outputs.as_slice();

    let seed = case.seed_wide.as_ref().map(|seed| {
        EncodedTensor::new(
            outputs[0].shape().to_vec(),
            extrema::encode_values(
                seed,
                if matches!(dtype, "f16" | "bf16") {
                    "f64"
                } else {
                    dtype
                },
            ),
        )
    });

    let vjp_request = seed.as_ref().map(|seed| {
        request
            .clone()
            .with_run_kind(RunKind::Vjp)
            .with_seed(seed.clone())
    });

    let actual_vjp = vjp_request
        .as_ref()
        .map(|request| split_outcome(candidate.execute(request)?))
        .transpose()?;

    let native_vjp = if let (Some(worker), Some(request)) =
        (reference.as_mut().filter(|_| oracle), vjp_request.as_ref())
    {
        Some(split_outcome(worker.execute(request)?)?)
    } else {
        None
    };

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
                CheckRow::new(kind, status, b"typed-extrema dispatch\n".to_vec())
                    .with_reason(reason)
                    .with_paths(actual.paths.clone()),
            );
            continue;
        }

        let comparison = match kind {
            CheckKind::AccuracyOracle => Some(extrema::compare_outputs(
                &actual.outputs,
                expected,
                &output_dtypes,
            )),
            CheckKind::ForwardStructure => native
                .as_ref()
                .map(|native| compare_structure(&actual.outputs, &native.outputs)),
            CheckKind::ForwardValues => native.as_ref().map(|native| {
                if let Some(expected) = extrema::native_full_outputs(case) {
                    extrema::compare_outputs(&native.outputs, &expected, &output_dtypes)
                } else {
                    extrema::compare_outputs(&actual.outputs, &native.outputs, &output_dtypes)
                }
            }),
            CheckKind::GradientOracle => actual_vjp
                .as_ref()
                .map(|actual| extrema::compare_gradients(&actual.grads, &gradients, dtype)),
            CheckKind::Vjp => {
                actual_vjp
                    .as_ref()
                    .zip(native_vjp.as_ref())
                    .map(|(actual, native)| {
                        extrema::compare_gradients(&actual.grads, &native.grads, dtype)
                    })
            }
            CheckKind::GradientState => actual_vjp.as_ref().map(|actual| {
                gradient_state::compare_state(&case.fixture, &actual.grads, &gradients)
            }),
            _ => unreachable!("typed extrema declares only supported checks"),
        };

        let mut row = comparison_row(kind, comparison).with_paths(actual.paths.clone());
        if kind == CheckKind::ForwardValues
            && extrema::full_zero_divergence(&case.family, &case.scenario, case.derivative_order)
        {
            let raw = native.as_ref().map(|native| {
                extrema::compare_outputs(&actual.outputs, &native.outputs, &output_dtypes).status()
            });
            row.evidence.extend_from_slice(format!("DIV-S17.36-full-extrema-zero-sign native_raw_parity={raw:?} independent_candidate_check_retained=true\n").as_bytes());
        }
        rows.push(row);
    }
    Ok(rows)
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
    let operation = request.operation_name();
    let baseline = gradient.map(|(actual, seed)| GradBaseline {
        slots: &actual.grads,
        seed,
    });

    let report = run_invariance(
        candidate,
        &actual.outputs,
        request,
        operation,
        if cfg!(feature = "parallel") { 4 } else { 1 },
        baseline,
    )?;

    Ok(CheckRow::new(
        CheckKind::CanonicalInvariance,
        status(report.status()),
        format!(
            "typed-extrema configs={} mismatches={} hardware_deferred={} ineligible={}\n",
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
        b"typed-extrema exact selection/native-I64 and divide-then-equality-mask\n".to_vec(),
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
                exactness: "typed-extrema-exact-selection-and-mask-v1",
            }
            .finish(),
        ));
    }
    row
}
