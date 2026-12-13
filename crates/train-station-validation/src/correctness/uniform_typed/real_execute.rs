//! Execution owner for requests whose last construction word names a real output dtype.

use crate::ValidationError;
use crate::correctness::arange_typed::Expected;
use crate::correctness::execute::CheckRow;
use crate::correctness::uniform_typed::real::RealScenario;
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{IsolatedWorker, WorkerOutcome};

pub(in crate::correctness) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = RealScenario::decode(&case.family, &case.attributes)?;
    let expected_error = match scenario.expected()? {
        Expected::Error(kind) => Some(kind),
        _ => None,
    };

    if scenario.name() != case.scenario
        || expected_error != case.expected_error_kind
        || expected_error.is_some() != case.expected_error
    {
        return Err(ValidationError::setup(
            "real constructor case differs from its attributes",
        ));
    }

    let mut request = scenario.request(&case.case_id)?;
    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    let actual = candidate.execute(&request)?;
    let native = match reference {
        Some(reference) if oracle => Some(reference.execute(&request)?),
        _ => None,
    };

    Ok(rows(case, scenario, (&actual, native.as_ref())))
}

pub(super) fn rows(
    case: &SeedCase,
    scenario: RealScenario,
    (actual, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let valid = scenario.judge(actual);
    let native_valid = native.map(|outcome| {
        if scenario.family == "linspace" || case.expected_error {
            scenario.judge(outcome)
        } else {
            scenario.judge_distribution(outcome)
        }
    });

    let paths = match actual {
        WorkerOutcome::Checked { paths, .. } => paths.as_slice(),
        _ => &[],
    };

    let evidence = format!(
        "real_constructor={} oracle_exact={valid} native_contract={native_valid:?}\n",
        scenario.name()
    );

    case.checks
        .iter()
        .map(|&kind| {
            let native_check = if case.expected_error {
                CheckKind::ExpectedError
            } else {
                CheckKind::ForwardValues
            };

            let (status, reason) = if !valid {
                (
                    CheckStatus::Fail,
                    Some("candidate differs from the independent constructor oracle".into()),
                )
            } else if kind == CheckKind::Dispatch {
                let holds = case.force_path.as_ref().is_none_or(|(name, version)| {
                    paths
                        .iter()
                        .any(|path| path.name() == name && path.version() == version)
                });
                (
                    if holds {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Fail
                    },
                    None,
                )
            } else if kind == native_check {
                match native_valid {
                    Some(true) => (CheckStatus::Pass, None),
                    Some(false) => (
                        CheckStatus::Fail,
                        Some("native constructor violates the declared contract".into()),
                    ),
                    None => (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".into()),
                    ),
                }
            } else {
                (CheckStatus::Pass, None)
            };

            CheckRow {
                kind,
                status,
                reason,
                comparison: None,
                paths: paths.to_vec(),
                evidence: evidence.as_bytes().to_vec(),
                accuracy: None,
                certified: None,
            }
        })
        .collect()
}
