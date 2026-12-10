//! Reconciliation of raw failed checks with accepted native-error certificates.
use std::collections::{HashMap, HashSet};

use super::integer;
use crate::ValidationError;
use crate::report::bundle::{Artifacts, read_bounded};
use crate::report::bundle::{payload, string};
use crate::report::fields::{get, object_of, schema_error};
use crate::report::{JsonObject, JsonValue};

pub(super) fn verify(
    inputs: (&[JsonValue], &HashMap<&str, Vec<&JsonObject>>),
    expected: (&HashSet<&str>, u64),
    source: (&JsonObject, &Artifacts),
) -> Result<(), ValidationError> {
    let (records, checks) = inputs;
    let (certified, certified_obligations) = expected;
    let (coverage, artifacts) = source;

    let artifact = get(coverage, "ledger")?;
    if get(object_of(artifact)?, "format")?.as_str() != Some("json") {
        return Ok(());
    }

    let value =
        crate::report::parse_json(&read_bounded(&artifacts.path(artifact)?, 16 * 1024 * 1024)?)?;
    let reconciliation = object_of(&value)?;

    if string(reconciliation, "kind")? != "raw-failure-reconciliation-v1" {
        return Err(schema_error("unknown coverage reconciliation"));
    }

    let raw_failed = records
        .iter()
        .filter(|record| {
            string(object_of(record).expect("schema"), "kind").ok() == Some("validation_result")
                && payload(record)
                    .ok()
                    .and_then(|payload| string(payload, "status").ok())
                    == Some("fail")
        })
        .count();

    if integer(reconciliation, "accepted_native_error_obligations")? != certified_obligations
        || integer(reconciliation, "raw_failed_checks")? != raw_failed as u64
        || integer(reconciliation, "certified_native_error_checks")? != certified.len() as u64
        || integer(reconciliation, "blocking_failed_checks")?
            != (raw_failed - certified.len()) as u64
    {
        return Err(schema_error(
            "raw failure/certificate counts do not reconcile",
        ));
    }

    let ids = get(reconciliation, "certified_check_ids")?
        .as_array()
        .ok_or_else(|| schema_error("certificate identity list absent"))?;
    let ids: HashSet<_> = ids
        .iter()
        .map(|id| {
            id.as_str()
                .ok_or_else(|| schema_error("certificate identity is not text"))
        })
        .collect::<Result<_, _>>()?;

    if &ids != certified {
        return Err(schema_error(
            "certificate identity list disagrees with raw failures",
        ));
    }

    if checks.values().flatten().any(|check| {
        string(check, "status").ok() == Some("fail")
            && string(check, "check_id")
                .ok()
                .is_some_and(|id| certified.contains(id))
            && string(check, "check_kind").ok() != Some("vjp")
    }) {
        return Err(schema_error("certificate authorizes an unrelated check"));
    }

    Ok(())
}
