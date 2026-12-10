//! Validated-run reader: per-case oracle state, shape class, and selected paths.

use std::collections::HashMap;
use std::path::Path;

mod certificates;
mod integrity;
mod shape;

use super::{OpHit, SourceRun, ValidatedPath};
use crate::report::{JsonObject, JsonValue, parse_json};
use crate::worker::RecipeId;
use crate::{ValidationError, ValidationErrorKind};
pub(in crate::benchmark) use integrity::reference_sha_matches;
use integrity::{candidate_sha_matches, verify_tree};
pub(in crate::benchmark) use shape::fixture_shape_class;
use shape::shape_class;

/// One oracle-kind outcome bound to a case.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Evidence {
    Pass,
    Fail,
    /// Structured hardware deferral. Not a pass and not a fail.
    Deferred,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum CaseOracle {
    /// No numeric evidence (expected error, alias-only, or unavailable forced ISA).
    NonOracle,
    Pass,
    /// Declared derivative/invariance evidence; does not establish forward accuracy.
    Supporting,
    /// Inconclusive that is neither allowed nor a hardware deferral.
    ClassVeto,
    Fail,
}

struct Case {
    id: String,
    operation: String,
    version: String,
    class: String,
    /// ISA suffix of the forced kernel (`add_cpu_avx512` → `avx512`), if any.
    kernel_isa: Option<String>,
    accuracy_required: bool,
    gradient_required: bool,
    invariance_required: bool,
    error_only: bool,
    payload: JsonObject,
}

struct Check {
    record_id: String,
    case_id: String,
    kind: String,
    status: String,
    reason: String,
    deferred_counts: bool,
    paths: Vec<String>,
    payload: JsonObject,
    certified: Option<crate::correctness::NativeErrorAcceptance>,
}

pub(in crate::benchmark) fn load(
    directory: &Path,
    profile: &str,
    candidate: &Path,
) -> Result<SourceRun, ValidationError> {
    let report = directory.join("report.jsonl");
    let bytes = std::fs::read(&report).map_err(|_| {
        ValidationError::new(
            ValidationErrorKind::Parse,
            "validated run missing report.jsonl",
        )
    })?;
    let mut run = SourceRun {
        run_id: "validated-run".to_string(),
        summary_id: "summary-0".to_string(),
        has_summary: false,
        checksum_match: true,
        identity_match: true,
        profile_id: String::new(),
        math_mode: String::new(),
        ops: Vec::new(),
        validated: Vec::new(),
    };
    let mut cases = Vec::new();
    let mut checks = Vec::new();
    let mut summary = None;
    let mut raw_fail_records = 0usize;
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.is_empty() {
            continue;
        }
        let value = parse_json(line)?;
        let Some(object) = value.as_object() else {
            continue;
        };
        if let Some(payload) = object.get("payload").and_then(JsonValue::as_object) {
            match str_of(object, "kind") {
                "run_summary" => summary = Some(payload.clone()),
                "validation_result" if str_of(payload, "status") == "fail" => raw_fail_records += 1,
                _ => {}
            }
        }
        read_record(object, &mut run, (&mut cases, &mut checks));
        if let Some(payload) = object.get("payload").and_then(JsonValue::as_object)
            && !verify_tree(&JsonValue::Object(payload.clone()), directory)
        {
            run.checksum_match = false;
        }
    }
    // Vet every raw failure globally before operation/oracle-kind filtering.
    // A passing summary cannot hide failed VJP/state/FD/structure or orphan rows.
    if raw_fail_records != checks.iter().filter(|check| check.status == "fail").count()
        || !certificates::verify_failures(directory, (&cases, &mut checks), summary.as_ref())?
    {
        run.has_summary = false;
    }
    if run.profile_id != profile || (run.math_mode != "strict" && !run.math_mode.is_empty()) {
        run.identity_match = false;
    }
    if !candidate_sha_matches(directory, candidate) || !run.has_summary {
        run.identity_match = false;
    }
    let unavailable = unavailable_isas(directory);
    assemble(&mut run, (&cases, &checks), &unavailable);
    Ok(run)
}

fn read_record(object: &JsonObject, run: &mut SourceRun, into: (&mut Vec<Case>, &mut Vec<Check>)) {
    let (cases, checks) = into;
    if run.run_id == "validated-run"
        && let Some(id) = object.get("run_id").and_then(JsonValue::as_str)
    {
        run.run_id = id.to_string();
    }
    let kind = object.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let Some(payload) = object.get("payload").and_then(JsonValue::as_object) else {
        return;
    };
    match kind {
        "run_summary" => {
            run.has_summary =
                str_of(payload, "completion") == "complete" && str_of(payload, "status") == "pass";
            if let Some(record) = object.get("record_id").and_then(JsonValue::as_str) {
                run.summary_id = record.to_string();
            }
        }
        "run_manifest" => read_manifest(payload, run),
        "case_definition" => cases.extend(read_case(payload)),
        "validation_result" => checks.extend(
            object
                .get("record_id")
                .and_then(JsonValue::as_str)
                .and_then(|record| read_check(payload, record)),
        ),
        _ => {}
    }
}

fn assemble(run: &mut SourceRun, parsed: (&[Case], &[Check]), unavailable: &[String]) {
    let (cases, checks) = parsed;
    let mut checks_by_case: HashMap<&str, Vec<&Check>> = HashMap::new();
    for check in checks {
        checks_by_case
            .entry(&check.case_id)
            .or_default()
            .push(check);
    }

    let mut names: Vec<&str> = Vec::new();
    for case in cases {
        if !names.contains(&case.operation.as_str()) {
            names.push(&case.operation);
        }
    }
    for name in names {
        let mut version = String::new();
        let (mut has_result, mut identity_ok, mut known) = (true, true, true);
        let (mut oracle_pass, mut operation_fail) = (false, false);
        let (mut passed_classes, mut vetoed_classes) = (Vec::new(), Vec::new());
        for case in cases.iter().filter(|case| case.operation == name) {
            let checks = checks_by_case
                .get(case.id.as_str())
                .map_or(&[][..], Vec::as_slice);
            if version.is_empty() {
                version.clone_from(&case.version);
            } else if version != case.version {
                identity_ok = false;
            }
            has_result &= !checks.is_empty();
            known &= RecipeId::from_contract(name, &case.version).is_some();
            let deferred_isa = case
                .kernel_isa
                .as_ref()
                .is_some_and(|isa| unavailable.contains(isa));
            match case_oracle_state(case, checks, deferred_isa) {
                CaseOracle::NonOracle => {}
                CaseOracle::Supporting => record_paths(run, case, checks),
                CaseOracle::Pass => {
                    oracle_pass = true;
                    push_class(&mut passed_classes, &case.class);
                    record_paths(run, case, checks);
                }
                CaseOracle::ClassVeto => push_class(&mut vetoed_classes, &case.class),
                CaseOracle::Fail => operation_fail = true,
            }
        }
        // Mixed contracts veto this operation, not unrelated certified work.
        run.ops.push(OpHit {
            name: name.to_string(),
            version,
            has_result,
            operation_fail: operation_fail || !identity_ok || !known || !oracle_pass,
            passed_classes,
            vetoed_classes,
        });
    }
}

fn push_class(classes: &mut Vec<String>, class: &str) {
    if !classes.iter().any(|item| item == class) {
        classes.push(class.to_string());
    }
}

fn record_paths(run: &mut SourceRun, case: &Case, checks: &[&Check]) {
    for check in checks {
        if check.status != "pass" && check.certified.is_none() {
            continue;
        }
        for path in &check.paths {
            let key = super::configuration_key(path).to_string();
            if !run.validated.iter().any(|entry| {
                entry.operation == case.operation
                    && entry.shape_class == case.class
                    && entry.configuration == key
            }) {
                let mut record_ids = vec![check.record_id.clone()];
                for oracle in checks
                    .iter()
                    .filter(|other| other.status == "pass" && is_oracle(&other.kind))
                {
                    if !record_ids.contains(&oracle.record_id) {
                        record_ids.push(oracle.record_id.clone());
                    }
                }
                run.validated.push(ValidatedPath {
                    operation: case.operation.clone(),
                    shape_class: case.class.clone(),
                    configuration: key,
                    record_ids,
                });
            }
        }
    }
}

fn case_oracle_state(case: &Case, checks: &[&Check], deferred_isa: bool) -> CaseOracle {
    let (mut accuracy, mut gradient, mut invariance) = (None, None, None);
    let (mut saw_oracle, mut hard_fail, mut blocking) = (false, false, false);
    let mut all_deferred = true;
    for check in checks {
        if check.status == "fail" && check.certified.is_none() {
            hard_fail = true;
            continue;
        }
        if !is_oracle(&check.kind) {
            continue;
        }
        saw_oracle = true;
        let allowed = check.status == "inconclusive"
            && crate::correctness::allowance_text(nonempty(&check.reason)).is_some();
        let evidence = if allowed {
            Evidence::Pass
        } else {
            classify_evidence(&check.status, deferred_isa || check.deferred_counts)
        };
        all_deferred &= evidence == Evidence::Deferred;
        match check.kind.as_str() {
            "accuracy_oracle" => accuracy = Some(evidence),
            "gradient_oracle" => gradient = Some(evidence),
            _ => invariance = Some(evidence),
        }
        if evidence == Evidence::Fail {
            blocking = true;
        }
    }
    if hard_fail {
        return CaseOracle::Fail;
    }
    if saw_oracle && deferred_isa && all_deferred {
        return CaseOracle::NonOracle;
    }
    if case.error_only {
        let error_passed = checks
            .iter()
            .any(|check| check.kind == "expected_error" && check.status == "pass");
        let invariant_passed = matches!(invariance, Some(Evidence::Pass | Evidence::Deferred))
            || (!case.invariance_required && invariance.is_none());
        return if error_passed && invariant_passed && !blocking {
            CaseOracle::NonOracle
        } else {
            CaseOracle::ClassVeto
        };
    }
    if !saw_oracle {
        return if case.accuracy_required || case.gradient_required || case.invariance_required {
            CaseOracle::ClassVeto
        } else {
            CaseOracle::NonOracle
        };
    }
    let accuracy_ok =
        accuracy == Some(Evidence::Pass) || (!case.accuracy_required && accuracy.is_none());
    let invariance_ok = matches!(invariance, Some(Evidence::Pass | Evidence::Deferred))
        || (!case.invariance_required && invariance.is_none());
    let gradient_ok = matches!(gradient, Some(Evidence::Pass | Evidence::Deferred))
        || (!case.gradient_required && gradient.is_none());
    if accuracy_ok && invariance_ok && gradient_ok && !blocking {
        if accuracy == Some(Evidence::Pass) {
            CaseOracle::Pass
        } else {
            CaseOracle::Supporting
        }
    } else {
        CaseOracle::ClassVeto
    }
}

fn nonempty(reason: &str) -> Option<&str> {
    if reason.is_empty() {
        None
    } else {
        Some(reason)
    }
}

/// A skip or inconclusive counts as deferred only on structured evidence:
/// the forced kernel's ISA is recorded unavailable, or the invariance counts
/// show hardware-deferred configurations with no mismatch or ineligible one.
fn classify_evidence(status: &str, structured_deferral: bool) -> Evidence {
    match status {
        "pass" => Evidence::Pass,
        "skipped" | "inconclusive" if structured_deferral => Evidence::Deferred,
        _ => Evidence::Fail,
    }
}

fn is_oracle(kind: &str) -> bool {
    matches!(
        kind,
        "accuracy_oracle" | "gradient_oracle" | "canonical_invariance"
    )
}

fn read_manifest(payload: &JsonObject, run: &mut SourceRun) {
    let Some(profile) = payload
        .get("profiles")
        .and_then(JsonValue::as_array)
        .and_then(|profiles| profiles.first())
        .and_then(JsonValue::as_object)
    else {
        return;
    };
    run.profile_id = str_of(profile, "profile_id").to_string();
    run.math_mode = str_of(profile, "math_mode").to_string();
}

fn read_case(payload: &JsonObject) -> Option<Case> {
    let operation = payload.get("operation").and_then(JsonValue::as_str)?;
    let kernel_isa = payload
        .get("obligation_ids")
        .and_then(JsonValue::as_array)
        .and_then(|ids| ids.first())
        .and_then(JsonValue::as_str)
        .and_then(|id| id.split('/').nth(4))
        .and_then(|kernel| kernel.rsplit_once("_cpu_"))
        .map(|(_, isa)| isa.to_string());
    let requires = |kind: &str, legacy: bool| {
        payload
            .get("required_checks")
            .and_then(JsonValue::as_array)
            .map_or(legacy, |checks| {
                checks.iter().any(|check| check.as_str() == Some(kind))
            })
    };
    Some(Case {
        id: payload
            .get("case_id")
            .and_then(JsonValue::as_str)?
            .to_string(),
        operation: operation.to_string(),
        version: str_of(payload, "semantic_version").to_string(),
        class: shape_class(
            operation,
            payload.get("inputs").and_then(JsonValue::as_array),
        ),
        kernel_isa,
        accuracy_required: requires("accuracy_oracle", true),
        gradient_required: requires("gradient_oracle", false),
        invariance_required: requires("canonical_invariance", true),
        error_only: payload
            .get("required_checks")
            .and_then(JsonValue::as_array)
            .is_some_and(|checks| {
                checks
                    .iter()
                    .any(|check| check.as_str() == Some("expected_error"))
                    && !checks
                        .iter()
                        .any(|check| check.as_str() == Some("accuracy_oracle"))
            }),
        payload: payload.clone(),
    })
}

fn read_check(payload: &JsonObject, record_id: &str) -> Option<Check> {
    let case_id = payload.get("case_id").and_then(JsonValue::as_str)?;
    let mut paths = Vec::new();
    for group in payload
        .get("selected_paths")
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
    {
        let Some(group) = group.as_object() else {
            continue;
        };
        if str_of(group, "engine_id") != "candidate" {
            continue;
        }
        for id in group
            .get("path_ids")
            .and_then(JsonValue::as_array)
            .unwrap_or_default()
        {
            if let Some(id) = id.as_str() {
                paths.push(id.to_string());
            }
        }
    }
    Some(Check {
        record_id: record_id.to_string(),
        case_id: case_id.to_string(),
        kind: str_of(payload, "check_kind").to_string(),
        status: str_of(payload, "status").to_string(),
        reason: str_of(payload, "reason").to_string(),
        deferred_counts: payload
            .get("invariance")
            .and_then(JsonValue::as_object)
            .is_some_and(invariance_deferred),
        paths,
        payload: payload.clone(),
        certified: None,
    })
}

fn invariance_deferred(invariance: &JsonObject) -> bool {
    let count = |name: &str| {
        invariance
            .get(name)
            .and_then(JsonValue::as_number)
            .and_then(|number| number.as_integer())
            .unwrap_or(-1)
    };
    count("hardware_deferred") > 0 && count("bitwise_mismatches") == 0 && count("ineligible") == 0
}

/// ISA suffixes whose CPU feature the validated run's `environment.txt` records false.
fn unavailable_isas(directory: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(directory.join("environment.txt")).unwrap_or_default();
    let mut unavailable = Vec::new();
    for (feature, isa) in [("avx512f", "avx512"), ("avx2", "avx2"), ("fma", "avx2")] {
        let key = format!("{feature}=false");
        if text.lines().any(|line| line.trim() == key)
            && !unavailable.iter().any(|item| item == isa)
        {
            unavailable.push(isa.to_string());
        }
    }
    unavailable
}

fn str_of<'a>(object: &'a JsonObject, name: &str) -> &'a str {
    object.get(name).and_then(JsonValue::as_str).unwrap_or("")
}
