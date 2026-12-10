//! Cross-record acceptance, exact ledger reconciliation and source eligibility.
mod reconciliation;
mod samples;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::ValidationError;
use crate::report::bundle::{Artifacts, payload, read_bounded, string};
use crate::report::fields::{get, object_of, schema_error};
use crate::report::{JsonObject, JsonValue};

/// Records grouped by case, with the fixture metadata of every case already checked.
#[derive(Default)]
struct RecordIndex<'a> {
    cases: HashMap<&'a str, &'a JsonObject>,
    checks: HashMap<&'a str, Vec<&'a JsonObject>>,
    obligations: HashMap<&'a str, Vec<&'a str>>,
}

/// Outcome counts of the required ledger checks against the observed results.
struct Tally {
    outcomes: [u64; 7],
    allowances: [u64; 2],
    certified_obligations: u64,
}

pub(super) fn verify(
    root: &Path,
    records: &[JsonValue],
    artifacts: &mut Artifacts,
) -> Result<(), ValidationError> {
    let index = index_records(records, artifacts)?;
    let RecordIndex { cases, checks, .. } = &index;
    let summary = payload(records.last().expect("report"))?;

    let coverage = object_of(get(summary, "coverage")?)?;
    let manifest = payload(&records[0])?;

    let timing = records.iter().any(|record| {
        payload(record).is_ok_and(|sample| {
            sample.get("experiment").and_then(JsonValue::as_str) == Some("timing")
        })
    });

    if timing {
        super::semantic_timing::verify(records, artifacts)?;
        return samples::verify(records);
    }

    let ledger_path = artifacts.path(get(manifest, "correctness_ledger")?)?;
    let bytes = read_bounded(&ledger_path, 16 * 1024 * 1024)?;
    let ledger = std::str::from_utf8(&bytes).map_err(|_| schema_error("ledger is not UTF8"))?;

    let Ledger {
        requirements: expected,
        divergence,
    } = ledger_requirements(ledger, cases)?;

    let certified_checks = certified_check_ids(root, cases, checks)?;
    let tally = tally_requirements(&expected, &index, &certified_checks)?;
    verify_coverage(coverage, (&expected, divergence), &tally)?;

    reconciliation::verify(
        (records, checks),
        (&certified_checks, tally.certified_obligations),
        (coverage, artifacts),
    )?;

    if string(summary, "status")? == "pass" {
        verify_passing_summary(cases, checks, &certified_checks)?;
    }

    samples::verify(records)?;
    Ok(())
}

/// Groups case definitions and results, and checks each case's fixture and recorded inputs.
fn index_records<'a>(
    records: &'a [JsonValue],
    artifacts: &mut Artifacts,
) -> Result<RecordIndex<'a>, ValidationError> {
    let mut index = RecordIndex::default();
    for record in records {
        let object = object_of(record)?;
        let value = payload(record)?;
        match string(object, "kind")? {
            "case_definition" => {
                let case = string(value, "case_id")?;
                index.cases.insert(case, value);

                let operation = string(value, "operation")?;
                for id in get(value, "obligation_ids")?.as_array().expect("schema") {
                    index
                        .obligations
                        .entry(ledger_identity(operation, id.as_str().expect("schema")))
                        .or_default()
                        .push(case);
                }

                verify_case_inputs(value, artifacts)?;
            }
            "validation_result" => {
                index
                    .checks
                    .entry(string(value, "case_id")?)
                    .or_default()
                    .push(value);
            }
            _ => {}
        }
    }

    Ok(index)
}

#[inline]
fn ledger_identity<'a>(operation: &str, identity: &'a str) -> &'a str {
    if operation == "gelu" && identity.starts_with("gelu/") {
        identity.strip_suffix("/tanh").unwrap_or(identity)
    } else {
        identity
    }
}

/// Rebuilds the recorded input metadata from the fixture bytes.
fn verify_case_inputs(case: &JsonObject, artifacts: &mut Artifacts) -> Result<(), ValidationError> {
    let bytes = read_bounded(&artifacts.path(get(case, "fixture")?)?, 256 * 1024 * 1024)?;
    let fixtures = [crate::Fixture::decode_with(
        &bytes,
        crate::ProtocolLimits::scaled(256 * 1024 * 1024),
    )?];

    let inputs = get(case, "inputs")?.as_array().expect("schema");
    let mut expected = Vec::new();
    for fixture in &fixtures {
        for tensor in fixture.tensors() {
            let base = fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
                .expect("decoded fixture");
            expected.push(crate::correctness::report_json::tensor_json(tensor, base)?);
        }
    }

    if expected != inputs {
        return Err(schema_error(
            "fixture/report metadata, arity, alias or recipe mismatch",
        ));
    }

    Ok(())
}

/// Identities of failed checks that a native-error certificate accepts.
fn certified_check_ids<'a>(
    root: &Path,
    cases: &HashMap<&str, &JsonObject>,
    checks: &HashMap<&str, Vec<&'a JsonObject>>,
) -> Result<HashSet<&'a str>, ValidationError> {
    let mut certified_checks = HashSet::new();
    for (case_id, observations) in checks {
        for check in observations {
            if string(check, "status")? == "fail"
                && crate::correctness::certificates::verify_report_exception(
                    root,
                    cases[case_id],
                    check,
                )?
                .is_some()
            {
                certified_checks.insert(string(check, "check_id")?);
            }
        }
    }
    Ok(certified_checks)
}

/// Counts, for every required ledger check, the observed outcome that discharges it.
fn tally_requirements(
    expected: &[(String, Vec<String>)],
    observed: &RecordIndex<'_>,
    certified_checks: &HashSet<&str>,
) -> Result<Tally, ValidationError> {
    let RecordIndex {
        obligations,
        checks,
        ..
    } = observed;

    let mut tally = Tally {
        outcomes: [0; 7],
        allowances: [0; 2],
        certified_obligations: 0,
    };
    for (id, required) in expected {
        // Older case identities precede the added oracle/invariance requirements.
        // Only their identity spelling migrates; every ledger check is still required.
        let alias = legacy_identity(id);
        let Some(case_ids) = obligations
            .get(id.as_str())
            .or_else(|| alias.as_deref().and_then(|id| obligations.get(id)))
        else {
            tally.outcomes[6] += required.len() as u64;
            continue;
        };

        for kind in required {
            let matching: Vec<_> = case_ids
                .iter()
                .flat_map(|case| checks.get(case).into_iter().flatten())
                .copied()
                .filter(|check| string(check, "check_kind").ok() == Some(kind))
                .collect();

            let is_certified = |check: &&JsonObject| {
                certified_checks.contains(string(check, "check_id").expect("schema"))
            };

            let chosen = matching
                .iter()
                .copied()
                .find(|check| string(check, "status").ok() != Some("pass") && !is_certified(check))
                .or_else(|| matching.iter().copied().find(is_certified))
                .or_else(|| matching.first().copied());

            let Some(check) = chosen else {
                tally.outcomes[6] += 1;
                continue;
            };

            let status = string(check, "status")?;
            let mut outcome = status_rank(status);
            if is_certified(&check) {
                tally.certified_obligations += 1;
                outcome = 0;
            } else if status == "inconclusive"
                && let Some(allowance) =
                    crate::correctness::allowance_text(get(check, "reason")?.as_str())
            {
                tally.allowances[usize::from(matches!(
                    allowance,
                    crate::correctness::InconclusiveAllowance::Nonsmooth
                ))] += 1;
                outcome = 0;
            }

            tally.outcomes[outcome] += 1;
        }
    }

    Ok(tally)
}

/// The summary's coverage counts must equal the tallied ledger outcomes exactly.
fn verify_coverage(
    coverage: &JsonObject,
    ledger: (&[(String, Vec<String>)], u64),
    tally: &Tally,
) -> Result<(), ValidationError> {
    let (expected, divergence) = ledger;
    let required: usize = expected.iter().map(|(_, checks)| checks.len()).sum();

    let keys = [
        "passed",
        "failed",
        "unsupported",
        "skipped",
        "inconclusive",
        "harness_errors",
        "pending",
    ];

    if integer(coverage, "required")? != required as u64
        || integer(coverage, "workspace_divergence")? != divergence
        || keys
            .iter()
            .zip(tally.outcomes)
            .any(|(key, count)| integer(coverage, key).ok() != Some(count))
    {
        return Err(schema_error(
            "summary does not match exact required ledger outcomes",
        ));
    }

    for (key, count) in ["allowed_midpoint", "allowed_nonsmooth"]
        .iter()
        .zip(tally.allowances)
    {
        if integer(coverage, key)? != count {
            return Err(schema_error("allowance count mismatch"));
        }
    }

    Ok(())
}

/// A passing summary may not hide an uncertified failure or an orphan result.
fn verify_passing_summary(
    cases: &HashMap<&str, &JsonObject>,
    checks: &HashMap<&str, Vec<&JsonObject>>,
    certified_checks: &HashSet<&str>,
) -> Result<(), ValidationError> {
    for (case_id, observations) in checks {
        for check in observations {
            if string(check, "status")? == "fail"
                && !certified_checks.contains(string(check, "check_id")?)
            {
                return Err(schema_error("passing summary hides a failed check"));
            }
            if !cases.contains_key(case_id) {
                return Err(schema_error("orphan result"));
            }
        }
    }
    Ok(())
}

fn legacy_identity(id: &str) -> Option<String> {
    let (prefix, checks) = id.rsplit_once('/')?;
    let checks: Vec<_> = checks
        .split('+')
        .filter(|check| {
            !matches!(
                *check,
                "accuracy_oracle" | "gradient_oracle" | "canonical_invariance"
            )
        })
        .collect();

    Some(format!("{prefix}/{}", checks.join("+")))
}

fn status_rank(status: &str) -> usize {
    match status {
        "pass" => 0,
        "fail" => 1,
        "unsupported" => 2,
        "skipped" => 3,
        "inconclusive" => 4,
        _ => 5,
    }
}

pub(super) fn integer(object: &JsonObject, key: &str) -> Result<u64, ValidationError> {
    get(object, key)?
        .as_number()
        .and_then(|value| value.as_integer())
        .and_then(|value| u64::try_from(value).ok())
        .ok_or_else(|| schema_error("expected nonnegative integer"))
}

struct Ledger {
    requirements: Vec<(String, Vec<String>)>,
    divergence: u64,
}

fn ledger_requirements(
    ledger: &str,
    cases: &HashMap<&str, &JsonObject>,
) -> Result<Ledger, ValidationError> {
    let mut result = Vec::new();
    let mut divergence = 0;
    let mut identities = HashSet::new();
    let mut families = HashSet::new();

    // Typed and graph recipes can discharge a different family from their operation.
    // Require the entire declared family, including its omitted obligations. Only
    // legacy cases without obligation identities fall back to the operation name.
    for case in cases.values() {
        let identities = get(case, "obligation_ids")?.as_array().expect("schema");
        if identities.is_empty() {
            families.insert(string(case, "operation")?);
        }
        for id in identities {
            if let Some((family, _)) = id.as_str().expect("schema").split_once('/') {
                families.insert(family);
            }
        }
    }

    let memory = ledger.starts_with("v5-obligations\n");
    let identified = ledger.starts_with("obligation_id ");

    for line in ledger.lines().skip(1) {
        let all_fields: Vec<_> = line.split_whitespace().collect();

        if all_fields.is_empty() {
            return Err(schema_error("empty ledger row"));
        }

        let fields = if identified {
            &all_fields[1..]
        } else {
            &all_fields[..]
        };

        let (id, checks) = if memory {
            if fields.len() != 2 {
                return Err(schema_error("invalid V5 ledger row"));
            }
            (
                fields[0].to_string(),
                fields[1].split(',').map(str::to_string).collect(),
            )
        } else {
            if fields.len() == 8 && matches!(fields[6], "reference_gap" | "future_gap") {
                // The generated final cell is empty for a nonrequired row with no checks.
                continue;
            }

            if fields.len() != 9 {
                return Err(schema_error("invalid shipping ledger row"));
            }

            if !families.contains(fields[0])
                || !matches!(fields[6], "supported_domain" | "workspace_divergence")
            {
                continue;
            }

            divergence += u64::from(fields[6] == "workspace_divergence");
            let mut checks: Vec<_> = fields[8].split(',').map(str::to_string).collect();
            checks.sort();

            let id = if identified {
                all_fields[0].to_string()
            } else {
                // Legacy ledgers added oracle checks after constructing the stable id.
                let identity_checks: Vec<_> = checks
                    .iter()
                    .filter(|check| {
                        !matches!(
                            check.as_str(),
                            "accuracy_oracle" | "gradient_oracle" | "canonical_invariance"
                        )
                    })
                    .cloned()
                    .collect();
                format!(
                    "{}/{}/{}/{}/{}/{}/{}",
                    fields[0],
                    fields[1],
                    fields[2],
                    fields[3],
                    fields[4],
                    fields[5],
                    identity_checks.join("+")
                )
            };
            (id, checks)
        };

        if !identities.insert(id.clone()) {
            return Err(schema_error("duplicate ledger obligation"));
        }
        result.push((id, checks));
    }

    if result.is_empty() {
        return Err(schema_error("empty required ledger"));
    }

    Ok(Ledger {
        requirements: result,
        divergence,
    })
}

#[cfg(test)]
mod tests;
