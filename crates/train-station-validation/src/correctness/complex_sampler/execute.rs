use crate::ValidationError;
use crate::correctness::complex_sampler::Scenario;
use crate::correctness::execute::CheckRow;
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{IsolatedWorker, WorkerOutcome};

pub(in crate::correctness) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = Scenario::decode(&case.family, &case.attributes)?;
    if scenario.name() != case.scenario {
        return Err(ValidationError::setup(
            "complex sampler scenario differs from its attributes",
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
    scenario: Scenario,
    (actual, native): (&WorkerOutcome, Option<&WorkerOutcome>),
) -> Vec<CheckRow> {
    let exact = scenario.exact(actual);
    let native_law = native.map(|native| scenario.law(native));
    let paths = match actual {
        WorkerOutcome::Checked { paths, .. } => paths.as_slice(),
        _ => &[],
    };

    case.checks
        .iter()
        .map(|&kind| {
            let (status, reason) = if !exact {
                (
                    CheckStatus::Fail,
                    Some("complex sample differs from the independent keyed oracle".into()),
                )
            } else if kind == CheckKind::Dispatch {
                let selected = case.force_path.as_ref().is_none_or(|(name, version)| {
                    paths
                        .iter()
                        .any(|path| path.name() == name && path.version() == version)
                });
                (
                    if selected {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Fail
                    },
                    None,
                )
            } else if kind == CheckKind::ForwardValues {
                match native_law {
                    Some(true) => (CheckStatus::Pass, None),
                    Some(false) => (
                        CheckStatus::Fail,
                        Some("complex native component distribution differs".into()),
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
                evidence: format!(
                    "{} exact={exact} native_component_law={native_law:?}\n",
                    scenario.name()
                )
                .into_bytes(),
                accuracy: None,
                certified: None,
            }
        })
        .collect()
}
