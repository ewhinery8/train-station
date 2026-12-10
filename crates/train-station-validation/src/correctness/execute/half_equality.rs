//! Half-comparison (`eq`, `ne`, `lt`, `le`, `gt` and `ge`) rows: exact Bool bytes against the independent expectation and, where the
//! obligation requires it, the pinned native result.

use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half;
use crate::correctness::execute::helpers::{dispatch_status, split_outcome};
use crate::correctness::execute::wide::row;
use crate::correctness::{
    CheckKind, CheckStatus, ComparisonPolicy, compare_structure, compare_values,
};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker};

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let fixture =
        dtype_half::equality_fixture(&case.scenario).expect("registered comparison fixture");

    execute_against(workers, (case, fixture.accepted()), oracle)
}

/// Run a Bool-output case and judge it against `expected` (and the native result where the
/// obligation requires it); the half comparisons and the wide predicates share it.
pub(super) fn execute_against(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    (case, accepted): (&SeedCase, &EncodedTensor),
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;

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

    let expected = std::slice::from_ref(accepted);
    let mut results = Vec::new();
    for &kind in &case.checks {
        let (status, reason) = match kind {
            CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), &actual.paths),
            CheckKind::AccuracyOracle => {
                let score = compare_values(&actual.outputs, expected, ComparisonPolicy::BOOL);
                (score.status(), score.reason().map(str::to_string))
            }
            CheckKind::ForwardStructure | CheckKind::ForwardValues => match &native {
                Some(native) => {
                    let score = if kind == CheckKind::ForwardStructure {
                        compare_structure(&actual.outputs, &native.outputs)
                    } else {
                        compare_values(&actual.outputs, &native.outputs, ComparisonPolicy::BOOL)
                    };
                    (score.status(), score.reason().map(str::to_string))
                }
                None => (
                    CheckStatus::Inconclusive,
                    Some("LibTorch reference unavailable".to_string()),
                ),
            },
            _ => unreachable!("a bool predicate declares only checks this engine executes"),
        };

        let evidence = format!(
            "bool predicate case={} expected={} actual={}\n",
            case.scenario,
            summary(expected),
            summary(&actual.outputs),
        );
        results.push(row(kind, status, reason, &actual.paths, &evidence));
    }

    Ok(results)
}

fn summary(values: &[EncodedTensor]) -> String {
    values
        .iter()
        .map(|value| {
            let prefix = &value.bytes()[..value.bytes().len().min(16)];
            format!("{:?}:{prefix:?}", value.shape())
        })
        .collect::<Vec<_>>()
        .join(";")
}
