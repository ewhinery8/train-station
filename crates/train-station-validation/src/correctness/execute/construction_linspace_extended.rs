//! Independent integer and complex constructor oracle with exact native comparison.

use crate::ValidationError;
use crate::correctness::arange_typed::Expected;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::construction::class_rows;
use crate::correctness::linspace_typed::extended::Scenario;
use crate::correctness::{CheckKind, SeedCase};
use crate::worker::IsolatedWorker;

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = Scenario::decode(&case.attributes)?;
    let error = match scenario.expected()? {
        Expected::Error(kind) => Some(kind),
        _ => None,
    };

    if scenario.name() != case.scenario
        || error != case.expected_error_kind
        || error.is_some() != case.expected_error
    {
        return Err(ValidationError::setup(
            "extended linspace case differs from its attributes",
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

    let evidence = format!(
        "extended_linspace={} oracle_exact={} native_exact={:?}\n",
        scenario.name(),
        scenario.judge(&actual),
        native.as_ref().map(|outcome| scenario.judge(outcome))
    );

    Ok(class_rows(
        (case, &evidence),
        (&actual, scenario.judge(&actual)),
        (
            Some(if error.is_some() {
                CheckKind::ExpectedError
            } else {
                CheckKind::ForwardValues
            }),
            native.as_ref().map(|outcome| scenario.judge(outcome)),
        ),
    ))
}
