//! Reverify all raw failures before oracle-kind filtering; no reason-prefix waiver.

use std::path::Path;

use super::{Case, Check, str_of};
use crate::ValidationError;
use crate::correctness::certificates::{read_artifact, verify_report_exception};
use crate::report::{JsonObject, JsonValue, parse_json};

pub(super) fn verify_failures(
    directory: &Path,
    parsed: (&[Case], &mut [Check]),
    summary: Option<&JsonObject>,
) -> Result<bool, ValidationError> {
    let (cases, checks) = parsed;
    let mut raw = 0usize;
    let mut certified = Vec::new();
    let mut blocking = 0usize;

    for check in checks.iter_mut().filter(|check| check.status == "fail") {
        raw += 1;
        let mut matched = false;
        for case in cases.iter().filter(|case| case.id == check.case_id) {
            let acceptance = verify_report_exception(directory, &case.payload, &check.payload)?;
            if matched && check.certified != acceptance {
                return Err(ValidationError::setup(
                    "native exception has conflicting case definitions",
                ));
            }
            check.certified = acceptance;
            matched = true;
        }
        if matched && check.certified.is_some() {
            certified.push(str_of(&check.payload, "check_id").to_string());
        } else {
            blocking += 1;
        }
    }

    if certified.is_empty() {
        return Ok(blocking == 0);
    }
    let Some(summary) = summary else {
        return Ok(false);
    };

    let artifacts = summary
        .get("artifacts")
        .and_then(JsonValue::as_array)
        .unwrap_or_default();
    let Some(artifact) = artifacts.iter().find(|value| {
        value
            .as_object()
            .is_some_and(|object| str_of(object, "artifact_id") == "ledger-reconciliation")
    }) else {
        return Ok(false);
    };

    let value = parse_json(&read_artifact(directory, artifact)?)?;
    let Some(object) = value.as_object() else {
        return Ok(false);
    };
    let number = |name: &str| {
        object
            .get(name)
            .and_then(JsonValue::as_number)
            .and_then(|value| value.as_integer())
    };
    let ids = object
        .get("certified_check_ids")
        .and_then(JsonValue::as_array)
        .unwrap_or_default();
    let actual_ids: Vec<_> = ids.iter().filter_map(JsonValue::as_str).collect();
    let expected_ids: Vec<_> = certified.iter().map(String::as_str).collect();

    if str_of(object, "kind") != "raw-failure-reconciliation-v1"
        || number("raw_failed_checks") != Some(raw as i64)
        || number("certified_native_error_checks") != Some(certified.len() as i64)
        || number("blocking_failed_checks") != Some(blocking as i64)
        || actual_ids != expected_ids
        || object.get("raw_status_preserved") != Some(&JsonValue::Bool(true))
        || str_of(object, "parity") != "not_claimed"
    {
        return Err(ValidationError::setup(
            "raw-failure/certified-exception reconciliation mismatch",
        ));
    }

    let ledger = object
        .get("ledger")
        .ok_or_else(|| ValidationError::setup("exception reconciliation lacks original ledger"))?;
    read_artifact(directory, ledger)?;

    Ok(blocking == 0)
}
