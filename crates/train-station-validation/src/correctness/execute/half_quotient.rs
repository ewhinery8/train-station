//! Half `div_trunc` rows: the exact result bytes against the capability's accepted tensor (the
//! native half or the independent half) and, where the obligation requires it, the pinned native
//! result.

use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half::{self, quotient};
use crate::correctness::execute::half_fmod::{self, Subject};
use crate::correctness::execute::helpers::{dispatch_status, split_outcome};
use crate::correctness::execute::wide::row;
use crate::correctness::{CheckKind, CheckStatus, compare_structure};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker};

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    if case.derivative_order == 1 {
        return execute_gradient(workers, case, oracle);
    }

    let (candidate, reference) = workers;
    let fixture =
        dtype_half::quotient_fixture(&case.scenario).expect("registered div_trunc fixture");
    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }
    let actual = split_outcome(candidate.execute(&request)?)?;

    let needs_native = case
        .checks
        .iter()
        .any(|kind| matches!(kind, CheckKind::ForwardStructure | CheckKind::ForwardValues));
    let native = match reference {
        Some(reference) if oracle && needs_native => {
            Some(split_outcome(reference.execute(&request)?)?)
        }
        _ => None,
    };

    let accepted = dtype_half::quotient_accepted(fixture);
    let mut results = Vec::new();
    for &kind in &case.checks {
        let (status, reason) = match kind {
            CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), &actual.paths),
            CheckKind::AccuracyOracle => exact(accepted, fixture.half, &actual.outputs),
            CheckKind::ForwardStructure => match &native {
                Some(native) => {
                    let score = compare_structure(&actual.outputs, &native.outputs);
                    (score.status(), score.reason().map(str::to_string))
                }
                None => unavailable(),
            },
            CheckKind::ForwardValues => match &native {
                Some(native) => exact_native(fixture.half, &actual.outputs, &native.outputs),
                None => unavailable(),
            },
            _ => unreachable!("half div_trunc declares only checks this engine executes"),
        };

        let evidence = format!(
            "half div_trunc case={} accepted={} actual={}\n",
            case.scenario,
            summary(std::slice::from_ref(accepted)),
            summary(&actual.outputs),
        );
        results.push(row(kind, status, reason, &actual.paths, &evidence));
    }

    Ok(results)
}

/// A seeded `div_trunc` case: every requested input receives its own positive zero (judged
/// against the independent cotangent and LibTorch) and every other slot stays undefined.
fn execute_gradient(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (fixture, vjp) = dtype_half::quotient_gradient_fixture(&case.scenario)
        .expect("registered div_trunc gradient fixture");
    let requested = |slot: usize, cotangent| {
        if case.fixture.tensors()[slot].leaf_id().is_some() {
            cotangent
        } else {
            &None
        }
    };

    half_fmod::run(
        workers,
        (case, oracle),
        Subject {
            operation: "div_trunc",
            half: fixture.dtype(),
            accepted: fixture.expected(),
            gradient: Some((
                &vjp.seed,
                [requested(0, &vjp.dividend), requested(1, &vjp.divisor)],
            )),
        },
    )
}

pub(super) fn unavailable() -> (CheckStatus, Option<String>) {
    (
        CheckStatus::Inconclusive,
        Some("LibTorch reference unavailable".to_string()),
    )
}

/// The output dtype as far as the bytes show it: four bytes per element is an F32 quotient (the
/// pre-switch promotion, now a fault), anything else the result half (an empty output has no
/// bytes to tell apart).
fn dtype_of(tensor: &EncodedTensor, half: &'static str) -> &'static str {
    let elements = tensor.shape().iter().product::<u64>() as usize;
    if elements > 0 && tensor.bytes().len() == elements * 4 {
        "f32"
    } else {
        half
    }
}

pub(in crate::correctness) fn exact(
    expected: &EncodedTensor,
    half: &'static str,
    outputs: &[EncodedTensor],
) -> (CheckStatus, Option<String>) {
    let [actual] = outputs else {
        return fail("output arity mismatch");
    };
    if quotient::matches(expected, half, dtype_of(actual, half), actual) {
        return (CheckStatus::Pass, None);
    }

    fail("div_trunc output differs from the accepted tensor")
}

fn exact_native(
    half: &'static str,
    outputs: &[EncodedTensor],
    native: &[EncodedTensor],
) -> (CheckStatus, Option<String>) {
    let [native] = native else {
        return fail("native output arity mismatch");
    };

    exact(native, half, outputs)
}

pub(super) fn fail(reason: &str) -> (CheckStatus, Option<String>) {
    (CheckStatus::Fail, Some(reason.to_string()))
}

pub(super) fn summary(values: &[EncodedTensor]) -> String {
    values
        .iter()
        .map(|value| {
            let prefix = &value.bytes()[..value.bytes().len().min(16)];
            format!("{:?}:{prefix:?}", value.shape())
        })
        .collect::<Vec<_>>()
        .join(";")
}

#[cfg(test)]
mod tests;
