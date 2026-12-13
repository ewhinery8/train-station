//! Strict receipt intake shares the Python runtime and source identity owner.

use std::collections::BTreeSet;
use std::path::Path;

use super::python::{
    RequestIdentity, array, closed, device, field, integer, invalid, number, object, text,
    verify_metadata,
};
use crate::ValidationError;
use crate::worker::RunKind;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct AdmissionIdentity {
    pub(super) case_id: String,
    pub(super) request_sha256: String,
    pub(super) fixture_sha256: String,
    pub(super) receipt_sha256: String,
    pub(super) effective_workers: u32,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(in crate::benchmark) struct TimedIdentity {
    pub(in crate::benchmark) request: RequestIdentity,
    pub(in crate::benchmark) run_kind: RunKind,
}

pub(super) fn verify_admission(
    provenance: &Path,
    role: (&Path, &Path, u32),
    expected: &[AdmissionIdentity],
) -> Result<(), ValidationError> {
    let value = verify_metadata(provenance, role, (false, "none"))?;
    let record = object(&value)?;
    if !array(record, "requests")?.is_empty() {
        return Err(invalid("Python admission executed numerical requests"));
    }

    let admissions = array(record, "admissions")?;
    if admissions.len() != expected.len() {
        return Err(invalid("Python admission count differs"));
    }

    for (admission, expected) in admissions.iter().zip(expected) {
        let admission = object(admission)?;
        closed(
            admission,
            &[
                "case_id",
                "request_sha256",
                "fixture_sha256",
                "receipt_sha256",
                "effective_workers",
            ],
        )?;
        if text(admission, "case_id")? != expected.case_id
            || text(admission, "request_sha256")? != expected.request_sha256
            || text(admission, "fixture_sha256")? != expected.fixture_sha256
            || text(admission, "receipt_sha256")? != expected.receipt_sha256
            || integer(admission, "effective_workers")? != i64::from(expected.effective_workers)
        {
            return Err(invalid("Python admission identity differs"));
        }
    }

    Ok(())
}

pub(in crate::benchmark) fn verify_timing(
    provenance: &Path,
    role: (&Path, &Path, u32),
    expected: &[TimedIdentity],
) -> Result<(), ValidationError> {
    if expected.is_empty()
        || expected
            .iter()
            .any(|expected| !matches!(expected.run_kind, RunKind::Forward | RunKind::Vjp))
    {
        return Err(invalid("Python timing requires genuine timed requests"));
    }
    let devices: BTreeSet<_> = expected
        .iter()
        .map(|expected| expected.request.executed_device.as_str())
        .collect();
    let value = verify_metadata(provenance, role, (true, device(&devices)))?;
    let record = object(&value)?;

    if !array(record, "admissions")?.is_empty() {
        return Err(invalid("Python timing has unrelated admission records"));
    }

    let requests = array(record, "requests")?;
    if requests.len() != expected.len() {
        return Err(invalid("Python timed request count differs"));
    }

    for (request, expected) in requests.iter().zip(expected) {
        let request = object(request)?;
        closed(
            request,
            &[
                "case_id",
                "request_sha256",
                "fixture_sha256",
                "outcome_sha256",
                "run_kind",
                "completed_calls",
                "effective_workers",
            ],
        )?;

        let identity = &expected.request;
        if text(request, "case_id")? != identity.case_id
            || text(request, "request_sha256")? != identity.request_sha256
            || text(request, "fixture_sha256")? != identity.fixture_sha256
            || text(request, "outcome_sha256")? != identity.outcome_sha256
            || integer(request, "run_kind")? != i64::from(expected.run_kind.as_u8())
            || integer(request, "effective_workers")? != i64::from(identity.effective_workers)
            || array(request, "completed_calls")?
                .iter()
                .map(number)
                .collect::<Result<Vec<_>, _>>()?
                != identity
                    .owner_calls
                    .iter()
                    .map(|&calls| i64::from(calls))
                    .collect::<Vec<_>>()
        {
            return Err(invalid("Python timed work identity differs"));
        }
    }

    if field(record, "timing_eligible")?.as_bool() != Some(true) {
        return Err(invalid("Python timed record lacks timed work"));
    }

    Ok(())
}
