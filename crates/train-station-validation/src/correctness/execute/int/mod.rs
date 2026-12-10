//! Execution of one integer-matrix case: the exact oracle (always), LibTorch where it answers,
//! bit invariance across worker counts, and the lowest failing index of a rejected conversion.

#![allow(clippy::min_ident_chars)]
use train_station::ErrorKind;

use super::CheckRow;
use crate::ValidationError;
use crate::correctness::dtype_int::{Expect, Floats, companion, expected, nan_rule};
use crate::correctness::execute::helpers::{
    SplitOutcome, dispatch_status, dump_outputs, paths_of, split_outcome,
};
use crate::correctness::execute::wide::{oracle_status, row};
use crate::correctness::oracle::{ForceConfig, run_with_configs};
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome, SeedCase, compare_structure};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker, WorkerOutcome};

/// The worker counts a conversion is re-run under; the kernel names its own schedules.
const SCHEDULES: [(&str, u32); 3] = [
    ("serial-scalar-cleanup", 1),
    ("team2-scalar-cleanup", 2),
    ("team4-scalar-cleanup", 4),
];

fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    if case.family == "cast_int" {
        return crate::correctness::dtype_int::force_configs(case);
    }

    let join_path = match case.family.as_str() {
        "stack_host" => Some("stack_cpu"),
        "concatenate_host" => Some("concatenate_cpu"),
        "compact_host" => Some("compact_cpu"),
        _ => None,
    };
    if let Some(path) = join_path {
        return vec![ForceConfig::scheduled(
            path,
            "1.0.0",
            ("opaque-serial".into(), 1),
        )];
    }

    if !matches!(
        case.family.as_str(),
        "cast_int" | "promote_int" | "contiguous_host" | "copy_host"
    ) && case.family.ends_with("_int")
    {
        return crate::correctness::dtype_int::force_configs(case);
    }

    SCHEDULES
        .iter()
        .map(|(schedule, workers)| ForceConfig {
            name: "copy_host_cpu".to_string(),
            version: "1.0.0".to_string(),
            configuration: Some((*schedule).to_string()),
            workers: Some(*workers),
            available: true,
        })
        .collect()
}

/// The number after the last `index ` in an error message.
fn failing_index(message: &str) -> Option<usize> {
    let rest = &message[message.rfind("index ")? + "index ".len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

fn first_difference(expected: &[u8], got: &[u8]) -> String {
    match expected
        .iter()
        .zip(got)
        .position(|(want, have)| want != have)
    {
        Some(at) => format!(
            "first differing byte {at}: expected {:#04x}, got {:#04x}",
            expected[at], got[at]
        ),
        None => format!("length {} expected, {} got", expected.len(), got.len()),
    }
}

/// The byte offset of the first element at which the two outputs differ, or `None` when they
/// agree. A NaN agrees with any NaN: its sign and payload are no part of the operation's
/// contract (LibTorch's vectorized `fmod` and the C library produce different ones), while
/// signed zeros and every other bit pattern stay exact; a complex element compares component
/// by component. No rule compares the bytes.
fn first_disagreement(rule: Option<Floats>, ours: &[u8], theirs: &[u8]) -> Option<usize> {
    let Some(floats) = rule else {
        return (ours != theirs).then(|| {
            ours.iter()
                .zip(theirs)
                .position(|(a, b)| a != b)
                .unwrap_or(ours.len().min(theirs.len()))
        });
    };

    floats
        .first_disagreement(ours, theirs)
        .map(|index| index * floats.width())
}

fn judge(
    expected: &Expect,
    rule: Option<Floats>,
    output: &EncodedTensor,
) -> (CheckStatus, Option<String>) {
    let Expect::Value { shape, bytes } = expected else {
        return (
            CheckStatus::Fail,
            Some("a value was produced where an error is expected".to_string()),
        );
    };

    let want: Vec<u64> = shape.iter().map(|dim| *dim as u64).collect();
    if output.shape() != want {
        return (
            CheckStatus::Fail,
            Some(format!(
                "shape {:?} expected, {:?} got",
                want,
                output.shape()
            )),
        );
    }

    if first_disagreement(rule, output.bytes(), bytes).is_none() {
        (CheckStatus::Pass, None)
    } else {
        (
            CheckStatus::Fail,
            Some(first_difference(bytes, output.bytes())),
        )
    }
}

fn comparison(status: CheckStatus, reason: Option<String>) -> ComparisonOutcome {
    ComparisonOutcome {
        status,
        reason,
        metrics: None,
    }
}

fn reference_rows(
    case: &SeedCase,
    candidate: &SplitOutcome,
    reference: Option<&SplitOutcome>,
) -> Vec<CheckRow> {
    let mut rows = Vec::new();
    for kind in [CheckKind::ForwardStructure, CheckKind::ForwardValues] {
        if !case.checks.contains(&kind) {
            continue;
        }
        let outcome = match reference {
            None => comparison(
                CheckStatus::Inconclusive,
                Some("reference oracle unavailable".to_string()),
            ),
            Some(reference) if kind == CheckKind::ForwardStructure => {
                compare_structure(&candidate.outputs, &reference.outputs)
            }
            Some(reference)
                if crate::correctness::dtype_int::promoted::base(&case.family).is_some()
                    || case.family == "logsumexp_int" =>
            {
                crate::correctness::compare_values(
                    &candidate.outputs,
                    &reference.outputs,
                    crate::correctness::value_policy(if case.family == "logsumexp_int" {
                        "logsumexp"
                    } else {
                        &case.family
                    }),
                )
            }
            Some(reference) => {
                let first = match (candidate.outputs.first(), reference.outputs.first()) {
                    (Some(left), Some(right)) => {
                        match first_disagreement(nan_rule(case), left.bytes(), right.bytes()) {
                            None => comparison(CheckStatus::Pass, None),
                            Some(at) => comparison(
                                CheckStatus::Fail,
                                Some(format!(
                                    "element at byte {at}: {}",
                                    first_difference(&right.bytes()[at..], &left.bytes()[at..])
                                )),
                            ),
                        }
                    }
                    _ => comparison(CheckStatus::Fail, Some("an output is missing".to_string())),
                };
                paired::require_second_output(
                    first,
                    (&candidate.outputs, &reference.outputs),
                    companion(case).is_some(),
                )
            }
        };

        let dump = reference
            .map(|reference| dump_outputs(&candidate.outputs, &reference.outputs))
            .unwrap_or_default();
        rows.push(
            CheckRow::new(kind, outcome.status(), dump)
                .with_paths(candidate.paths.clone())
                .with_reason(outcome.reason().map(str::to_string))
                .with_comparison(Some(outcome)),
        );
    }
    rows
}

/// Whether a call outcome is the expected typed failure at the oracle's lowest index.
fn judge_failure(
    outcome: &WorkerOutcome,
    expected: (&ErrorKind, &Option<usize>),
) -> (CheckStatus, Option<String>) {
    let (kind, index) = expected;
    let WorkerOutcome::Failure {
        operation_kind,
        message,
        ..
    } = outcome
    else {
        return (
            CheckStatus::Fail,
            Some("the call succeeded where an error is expected".to_string()),
        );
    };

    if *operation_kind != Some(*kind) {
        return (
            CheckStatus::Fail,
            Some(format!(
                "error kind {operation_kind:?} where {kind:?} is expected"
            )),
        );
    }

    match (index, failing_index(message)) {
        (Some(want), Some(got)) if *want == got => (CheckStatus::Pass, None),
        (Some(want), got) => (
            CheckStatus::Fail,
            Some(format!(
                "lowest failing index {want} expected, {got:?} reported: {message}"
            )),
        ),
        (None, _) => (CheckStatus::Pass, None),
    }
}

/// An expected error: the candidate fails with the typed kind, at the oracle's lowest index.
fn error_rows(
    expectation: (&SeedCase, &Expect),
    candidate: (&mut IsolatedWorker, &CaseRequest, &WorkerOutcome),
    reference: &mut Option<IsolatedWorker>,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (case, expected) = expectation;
    let Expect::Error { kind, index } = expected else {
        // A value is expected: every required check of the case fails, so the run cannot
        // complete with a rejected call hiding behind checks that never ran.
        let reason = "an error was produced where a value is expected";
        return Ok(case
            .checks
            .iter()
            .map(|check| {
                row(
                    *check,
                    CheckStatus::Fail,
                    Some(reason.to_string()),
                    &paths_of(candidate.2),
                    "unexpected error",
                )
            })
            .collect());
    };

    let (worker, request, outcome) = candidate;
    let (mut status, mut reason) = judge_failure(outcome, (kind, index));

    // A row LibTorch shares (a zero divisor): the reference worker must fail with the same
    // typed kind, so the two libraries agree that the call is an error.
    if status == CheckStatus::Pass && case.equivalence == "direct" {
        match reference {
            Some(reference) => match reference.execute(request)? {
                WorkerOutcome::Failure { operation_kind, .. } if operation_kind == Some(*kind) => {}
                WorkerOutcome::Failure { operation_kind, .. } => {
                    status = CheckStatus::Fail;
                    reason = Some(format!(
                        "reference error kind {operation_kind:?} where {kind:?} is expected"
                    ));
                }
                _ => {
                    status = CheckStatus::Fail;
                    reason = Some("the reference succeeded where an error is expected".to_string());
                }
            },
            None => {
                status = CheckStatus::Inconclusive;
                reason = Some("reference oracle unavailable".to_string());
            }
        }
    }

    let mut rows = Vec::new();
    if case.checks.contains(&CheckKind::CanonicalInvariance) {
        rows.push(failure_invariance_row(
            case,
            (worker, request),
            (kind, index),
        )?);
    }
    if case.checks.contains(&CheckKind::ExpectedError) {
        rows.insert(0, typed_error_row((status, reason), outcome));
    }
    Ok(rows)
}

/// The failure must repeat under every forced schedule the case names.
fn failure_invariance_row(
    case: &SeedCase,
    candidate: (&mut IsolatedWorker, &CaseRequest),
    expected: (&ErrorKind, &Option<usize>),
) -> Result<CheckRow, ValidationError> {
    let (worker, request) = candidate;
    let (mut mismatches, mut compared) = (0u32, 0u32);

    for config in force_configs(case) {
        if !config.available {
            continue;
        }
        let (Some(schedule), Some(workers)) = (config.configuration.as_deref(), config.workers)
        else {
            continue;
        };
        let forced = CaseRequest::new(
            format!("{}-inv-{compared}", request.case_id()),
            (request.operation_name(), request.semantic_version()),
            (request.attributes().to_vec(), request.fixture().to_vec()),
        )
        .with_force_schedule((&config.name, &config.version), (schedule, workers));
        let (forced_status, _) = judge_failure(&worker.execute(&forced)?, expected);
        compared += 1;
        mismatches += u32::from(forced_status != CheckStatus::Pass);
    }

    Ok(row(
        CheckKind::CanonicalInvariance,
        if mismatches == 0 && compared > 0 {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        if compared == 0 {
            Some("no forced failure configuration executed".to_string())
        } else {
            (mismatches != 0)
                .then(|| format!("{mismatches} forced configurations disagree on the failure"))
        },
        &[],
        &format!("configs={compared} mismatches={mismatches}\n"),
    ))
}

/// The expected-error row: the judged status, downgraded when the failing call mutated state.
fn typed_error_row(judged: (CheckStatus, Option<String>), outcome: &WorkerOutcome) -> CheckRow {
    let (mut status, mut reason) = judged;

    if status == CheckStatus::Pass
        && !matches!(
            outcome,
            WorkerOutcome::Failure {
                mutation_atomic: true,
                ..
            }
        )
    {
        status = CheckStatus::Fail;
        reason = Some("the failing call was not atomic".to_string());
    }

    row(
        CheckKind::ExpectedError,
        status,
        reason.clone(),
        &paths_of(outcome),
        &reason.unwrap_or_else(|| "typed error at the lowest index".to_string()),
    )
}

pub(super) fn run_int_case(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let expected = expected(case)
        .ok_or_else(|| ValidationError::setup("no expectation for an integer case"))?;

    let forward = request::forward_request(case)?;
    let outcome = candidate.execute(&forward)?;

    if matches!(expected, Expect::Error { .. }) || matches!(outcome, WorkerOutcome::Failure { .. })
    {
        let reference = if oracle { reference } else { &mut None };
        return error_rows(
            (case, &expected),
            (candidate, &forward, &outcome),
            reference,
        );
    }

    let outcome = split_outcome(outcome)?;
    let mut rows = Vec::new();

    if case.checks.contains(&CheckKind::Dispatch) {
        let (status, reason) = dispatch_status(case.force_path.as_ref(), &outcome.paths);
        rows.push(row(
            CheckKind::Dispatch,
            status,
            reason.clone(),
            &outcome.paths,
            &reason.unwrap_or_else(|| "dispatch observed".to_string()),
        ));
    }

    let wants_reference = case.checks.contains(&CheckKind::ForwardStructure)
        || case.checks.contains(&CheckKind::ForwardValues);

    let reference_outcome = if oracle && wants_reference {
        let worker = reference
            .as_mut()
            .ok_or_else(|| ValidationError::setup("reference worker missing"))?;
        Some(split_outcome(worker.execute(&forward)?)?)
    } else {
        None
    };

    rows.extend(reference_rows(case, &outcome, reference_outcome.as_ref()));
    let Some(output) = outcome.outputs.first() else {
        return Err(ValidationError::setup("candidate produced no output"));
    };

    if case.checks.contains(&CheckKind::AccuracyOracle) {
        let (status, reason) = if case.family == "logsumexp_int" {
            crate::correctness::dtype_int::logsumexp::accuracy(case, output)
        } else if crate::correctness::dtype_int::promoted::base(&case.family).is_some() {
            crate::correctness::dtype_int::promoted::accuracy(case, output)
        } else {
            paired::judge_second_output(
                judge(&expected, nan_rule(case), output),
                (case, &expected),
                &outcome.outputs,
            )
        };
        rows.push(row(
            CheckKind::AccuracyOracle,
            status,
            reason.clone(),
            &outcome.paths,
            &reason.unwrap_or_else(|| {
                if crate::correctness::dtype_int::promoted::base(&case.family).is_some() {
                    "promoted F32 math oracle matched\n".to_string()
                } else {
                    "exact integer oracle matched\n".to_string()
                }
            }),
        ));
    }

    if case.checks.contains(&CheckKind::CanonicalInvariance) {
        let invariance = run_with_configs(
            candidate,
            &outcome.outputs,
            &forward,
            force_configs(case),
            None,
        )?;
        let evidence = format!(
            "configs={} mismatches={} hardware_deferred={} ineligible={}\n",
            invariance.configs_compared(),
            invariance.bitwise_mismatches(),
            invariance.hardware_deferred(),
            invariance.ineligible()
        );

        rows.push(
            CheckRow::new(
                CheckKind::CanonicalInvariance,
                if invariance.configs_compared() == 0 {
                    CheckStatus::Fail
                } else {
                    oracle_status(invariance.status())
                },
                evidence.into_bytes(),
            )
            .with_paths(invariance.matched_paths().to_vec())
            .with_reason(if invariance.configs_compared() == 0 {
                Some("no forced value configuration executed".to_string())
            } else {
                invariance.reason().map(str::to_string)
            }),
        );
    }

    Ok(rows)
}

mod paired;
mod request;
#[cfg(test)]
mod tests;
