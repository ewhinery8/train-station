//! Persist doctor setup JSON and optional provenance JSONL.

mod provenance;

use std::fs;
use std::path::Path;

use super::doctor::{DoctorReport, DoctorRequest, EngineStatus};
use crate::ValidationError;
use crate::report::bundle::io_error;
use crate::report::{
    JsonNumber, JsonRecord, JsonValue, RecordHeader, RecordKind, write_json, write_jsonl_record,
};
use provenance::{
    environment_text, hashed_artifact, libtorch_cmake, persist, persist_inspect,
    provenance_manifest, schema_status, utc_now,
};

pub(crate) fn write_report(
    request: &DoctorRequest,
    report: &DoctorReport,
) -> Result<(), ValidationError> {
    fs::create_dir_all(request.output()).map_err(io_error)?;
    write_setup(request, report)?;
    if request.reference_artifact().is_some() {
        write_jsonl(request, report)?;
    }
    Ok(())
}

fn write_setup(request: &DoctorRequest, report: &DoctorReport) -> Result<(), ValidationError> {
    let path = request.output().join("doctor-setup.json");

    let reason = match report.reference().reason() {
        Some(reason) => JsonValue::String(reason.to_string()),
        None => JsonValue::Null,
    };
    let value = JsonValue::pairs(&[
        (
            "candidate_status",
            JsonValue::String(report.candidate().status().as_str().to_string()),
        ),
        (
            "reference_status",
            JsonValue::String(report.reference().status().as_str().to_string()),
        ),
        ("reason", reason),
        ("complete_oracle", JsonValue::Bool(report.complete_oracle())),
        (
            "native_accepted",
            JsonValue::Bool(report.reference().native_accepted()),
        ),
    ])?;

    let mut bytes = Vec::new();
    write_json(&value, &mut bytes)?;
    fs::write(path, bytes).map_err(io_error)
}

fn write_jsonl(request: &DoctorRequest, report: &DoctorReport) -> Result<(), ValidationError> {
    let root = request.output();
    persist(root, "doctor-ledger.txt", b"doctor-ledger\n")?;
    persist(root, "doctor-schedule.txt", b"none\n")?;
    persist(root, "controller.txt", b"train-station-validate doctor\n")?;
    persist_inspect(root, "doctor-exe.txt", request.candidate())?;

    if let Some(reference) = request.reference() {
        persist_inspect(root, "doctor-reference-exe.txt", reference)?;
    } else {
        persist(
            root,
            "doctor-reference-exe.txt",
            b"reference worker unavailable\n",
        )?;
    }

    persist(root, "doctor-build.txt", b"workspace\n")?;
    persist(root, "doctor-caps.txt", b"dtype=f32 device=cpu\n")?;
    persist(root, "doctor-link.txt", b"installed packaging declarations; actual doctor/timed-child library maps unobserved; requested strict descriptor does not enforce native math mode\n")?;
    persist(
        root,
        "doctor-libtorch-build.txt",
        crate::worker::reference_provenance::build_record()?.as_bytes(),
    )?;
    persist_inspect(root, "doctor-libtorch.txt", &libtorch_cmake())?;
    persist(root, "doctor-env.txt", environment_text().as_bytes())?;
    persist(root, "doctor-profile.txt", b"profile=doctor\n")?;
    persist(root, "doctor-compare.txt", b"n/a\n")?;
    persist(root, "doctor-sample.txt", b"none\n")?;

    let path = root.join("doctor.jsonl");
    let mut file = fs::File::create(path).map_err(io_error)?;
    write_jsonl_record(&mut file, &manifest_record(root)?)?;
    write_jsonl_record(&mut file, &result_record(root, report)?)?;
    write_jsonl_record(&mut file, &summary_record(root, report)?)
}

fn manifest_record(root: &std::path::Path) -> Result<JsonRecord, ValidationError> {
    Ok(JsonRecord::new(
        RecordHeader::new("doctor-run", "manifest-0", 0),
        RecordKind::RunManifest,
        provenance_manifest(root)?,
    ))
}

fn result_record(root: &Path, report: &DoctorReport) -> Result<JsonRecord, ValidationError> {
    let status = report.reference().status();
    let reason = match status {
        EngineStatus::Pass => JsonValue::Null,
        _ => JsonValue::String(
            report
                .reference()
                .reason()
                .unwrap_or("reference gate incomplete")
                .to_string(),
        ),
    };
    let payload = JsonValue::pairs(&[
        ("case_id", JsonValue::String("doctor-reference".to_string())),
        (
            "check_id",
            JsonValue::String("reference-engine".to_string()),
        ),
        ("check_kind", JsonValue::String("harness".to_string())),
        (
            "targets",
            JsonValue::Array(vec![JsonValue::String("reference".to_string())]),
        ),
        (
            "engine_ids",
            JsonValue::Array(vec![JsonValue::String("libtorch".to_string())]),
        ),
        (
            "status",
            JsonValue::String(schema_status(status).to_string()),
        ),
        ("reason", reason),
        ("comparison", JsonValue::Null),
        ("selected_paths", JsonValue::Array(vec![])),
        (
            "evidence",
            JsonValue::Array(vec![hashed_artifact(
                root,
                "doctor-setup",
                "doctor-setup.json",
            )?]),
        ),
        ("max_ulp", JsonValue::Null),
        ("ulp_histogram", JsonValue::Null),
        ("bound_ratio_max", JsonValue::Null),
        ("invariance", JsonValue::Null),
        ("oracle_disagrees_with_libtorch", JsonValue::Null),
        (
            "replay",
            JsonValue::String(
                "train-station-validate doctor --run doctor-run --check reference-engine"
                    .to_string(),
            ),
        ),
    ])?;

    Ok(JsonRecord::new(
        RecordHeader::new("doctor-run", "result-0", 1),
        RecordKind::ValidationResult,
        payload,
    ))
}

fn summary_record(
    root: &std::path::Path,
    report: &DoctorReport,
) -> Result<JsonRecord, ValidationError> {
    let status = report.reference().status();
    let passed = i64::from(status == EngineStatus::Pass);
    let unsupported = i64::from(status == EngineStatus::Unsupported);
    let harness = i64::from(status == EngineStatus::HarnessError);
    let pending = i64::from(status == EngineStatus::Incomplete);

    let coverage = JsonValue::pairs(&[
        ("required", JsonValue::Number(JsonNumber::integer(1)?)),
        ("passed", JsonValue::Number(JsonNumber::integer(passed)?)),
        ("failed", JsonValue::Number(JsonNumber::integer(0)?)),
        (
            "unsupported",
            JsonValue::Number(JsonNumber::integer(unsupported)?),
        ),
        ("skipped", JsonValue::Number(JsonNumber::integer(0)?)),
        ("inconclusive", JsonValue::Number(JsonNumber::integer(0)?)),
        (
            "harness_errors",
            JsonValue::Number(JsonNumber::integer(harness)?),
        ),
        ("pending", JsonValue::Number(JsonNumber::integer(pending)?)),
        (
            "workspace_divergence",
            JsonValue::Number(JsonNumber::integer(0)?),
        ),
        (
            "allowed_midpoint",
            JsonValue::Number(JsonNumber::integer(0)?),
        ),
        (
            "allowed_nonsmooth",
            JsonValue::Number(JsonNumber::integer(0)?),
        ),
        (
            "ledger",
            hashed_artifact(root, "ledger", "doctor-ledger.txt")?,
        ),
    ])?;

    let reason = report
        .reference()
        .reason()
        .unwrap_or("doctor reference gate");
    let payload = JsonValue::pairs(&[
        ("finished_at", JsonValue::String(utc_now())),
        (
            "completion",
            JsonValue::String(
                if status == EngineStatus::Incomplete {
                    "incomplete"
                } else {
                    "complete"
                }
                .to_string(),
            ),
        ),
        (
            "status",
            JsonValue::String(schema_status(status).to_string()),
        ),
        (
            "reason",
            if status == EngineStatus::Pass {
                JsonValue::Null
            } else {
                JsonValue::String(reason.to_string())
            },
        ),
        ("parity", JsonValue::String("not_claimed".to_string())),
        ("coverage", coverage),
        ("statistics", JsonValue::Array(vec![])),
        ("performance_comparisons", JsonValue::Array(vec![])),
        (
            "artifacts",
            JsonValue::Array(vec![hashed_artifact(
                root,
                "doctor-setup",
                "doctor-setup.json",
            )?]),
        ),
    ])?;

    Ok(JsonRecord::new(
        RecordHeader::new("doctor-run", "summary-0", 2),
        RecordKind::RunSummary,
        payload,
    ))
}
