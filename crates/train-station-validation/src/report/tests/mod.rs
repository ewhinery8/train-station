//! Synthetic schema/stream fixtures; never oracle provenance.
#![allow(clippy::min_ident_chars)]

pub(super) mod regression;
pub(super) mod writer;

use crate::ValidationErrorKind;
use crate::report::fields::schema_error;
use crate::report::{
    JsonNumber, JsonRecord, JsonValue, RecordHeader, RecordKind, write_jsonl_record,
};
use crate::report::{validate_jsonl_record_schema, validate_jsonl_report};

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

#[test]
fn all_record_kinds_roundtrip() {
    let records = synthetic_run().expect("synthetic");

    let mut report = Vec::new();
    for record in &records {
        write_jsonl_record(&mut report, record).expect("write");
    }
    validate_jsonl_report(&report).expect("report");

    let mut again = Vec::new();
    for record in &records {
        write_jsonl_record(&mut again, record).expect("rewrite");
    }

    assert_eq!(report, again);
}

#[test]
fn rejects_malformed_status_nulls_and_duplicates() {
    let pass = String::from_utf8(validation_line(true).expect("pass")).expect("utf8");
    validate_jsonl_record_schema(pass.as_bytes()).expect("valid pass");

    let fail_reason = pass.replace("\"reason\":null", "\"reason\":\"x\"");
    assert_eq!(
        validate_jsonl_record_schema(fail_reason.as_bytes())
            .expect_err("pass+reason")
            .kind(),
        ValidationErrorKind::Codec
    );

    let extra = pass.replace("\"replay\":", "\"nope\":1,\"replay\":");
    assert!(validate_jsonl_record_schema(extra.as_bytes()).is_err());

    let empty_evidence = pass.replace(
            "\"evidence\":[{\"artifact_id\":\"evidence-0\",\"path\":\"synthetic/artifact.bin\",\"format\":\"bin\",\"byte_length\":4,\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}]",
            "\"evidence\":[]",
        );
    assert!(validate_jsonl_record_schema(empty_evidence.as_bytes()).is_err());

    let mut report = Vec::new();
    for record in synthetic_run().expect("run") {
        write_jsonl_record(&mut report, &record).expect("write");
    }
    let duplicated = [report.clone(), report].concat();
    assert!(validate_jsonl_report(&duplicated).is_err());
    let _ = schema_error("ok");
}

pub(super) fn synthetic_run() -> Result<Vec<JsonRecord>, crate::ValidationError> {
    Ok(vec![
        JsonRecord::new(
            RecordHeader::new("run-v1", "manifest-0", 0),
            RecordKind::RunManifest,
            manifest()?,
        ),
        JsonRecord::new(
            RecordHeader::new("run-v1", "case-0", 1),
            RecordKind::CaseDefinition,
            case_def()?,
        ),
        JsonRecord::new(
            RecordHeader::new("run-v1", "result-0", 2),
            RecordKind::ValidationResult,
            validation(true)?,
        ),
        JsonRecord::new(
            RecordHeader::new("run-v1", "sample-0", 3),
            RecordKind::BenchmarkSample,
            sample()?,
        ),
        JsonRecord::new(
            RecordHeader::new("run-v1", "summary-0", 4),
            RecordKind::RunSummary,
            summary()?,
        ),
    ])
}

fn validation_line(pass: bool) -> Result<Vec<u8>, crate::ValidationError> {
    let record = JsonRecord::new(
        RecordHeader::new("run-v1", "result-0", 0),
        RecordKind::ValidationResult,
        validation(pass)?,
    );

    let mut line = Vec::new();
    write_jsonl_record(&mut line, &record)?;
    Ok(line)
}

fn artifact(id: &str) -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("artifact_id", s(id)),
        ("path", s("synthetic/artifact.bin")),
        ("format", s("bin")),
        ("byte_length", n(4)?),
        ("sha256", s(SHA)),
    ])
}

fn s(text: &str) -> JsonValue {
    JsonValue::String(text.to_string())
}

fn n(value: i64) -> Result<JsonValue, crate::ValidationError> {
    Ok(JsonValue::Number(JsonNumber::integer(value)?))
}

fn f(value: f64) -> Result<JsonValue, crate::ValidationError> {
    Ok(JsonValue::Number(JsonNumber::float(value)?))
}

fn engine(role: &str) -> Result<JsonValue, crate::ValidationError> {
    let mut fields = vec![
        ("engine_id", s(role)),
        ("role", s(role)),
        ("name", s("synthetic")),
        ("version", s("0.4.0")),
        ("mode", s("eager")),
        ("release_build", JsonValue::Bool(true)),
        ("source_revision", s("synthetic-revision")),
        ("executable", artifact(&format!("{role}-exe"))?),
        ("build_manifest", artifact(&format!("{role}-build"))?),
        ("capabilities", artifact(&format!("{role}-caps"))?),
        ("linkage_evidence", artifact(&format!("{role}-link"))?),
        ("settings", JsonValue::object(Vec::new())?),
    ];

    if role == "reference" {
        fields.push(("reference_distribution", artifact("reference-dist")?));
    }

    JsonValue::pairs(&fields)
}

fn manifest() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("created_at", s("2026-09-19T00:00:00Z")),
        ("design_revision", s("astra-1")),
        ("protocol_version", s("1")),
        ("fixture_format_version", s("1.0.0")),
        ("controller", artifact("controller")?),
        ("hardware_id", s("cpu-host")),
        (
            "environment",
            JsonValue::pairs(&[
                ("operating_system", s("linux")),
                ("architecture", s("x86_64")),
                ("cpu", s("synthetic-cpu")),
                ("devices", JsonValue::Array(vec![s("cpu")])),
                ("controls", JsonValue::object(Vec::new())?),
                ("details", artifact("env")?),
            ])?,
        ),
        (
            "engines",
            JsonValue::Array(vec![engine("candidate")?, engine("reference")?]),
        ),
        (
            "profiles",
            JsonValue::Array(vec![JsonValue::pairs(&[
                ("profile_id", s("cpu")),
                ("math_mode", s("strict")),
                ("precision", s("f32")),
                ("gradient_mode", s("no_grad")),
                ("threads", JsonValue::object(Vec::new())?),
                ("configuration", artifact("profile-cfg")?),
                ("comparison_policy", artifact("compare")?),
                ("sampling_policy", artifact("sample")?),
                ("performance_policy", s("report_only")),
            ])?]),
        ),
        ("correctness_ledger", artifact("ledger")?),
        ("benchmark_schedule", artifact("schedule")?),
        ("doctor_evidence", artifact("doctor")?),
        ("artifact_stores", JsonValue::Array(vec![])),
        ("validation_sources", JsonValue::Array(vec![])),
    ])
}

fn case_def() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("case_id", s("case-0")),
        ("operation", s("add")),
        ("semantic_version", s("1.0.0")),
        ("profile_id", s("cpu")),
        ("contract", artifact("contract")?),
        ("fixture", artifact("fixture")?),
        ("attributes", artifact("attrs")?),
        (
            "inputs",
            JsonValue::Array(vec![tensor("left")?, tensor("right")?]),
        ),
        ("output_count", n(1)?),
        ("gradient_inputs", JsonValue::Array(vec![])),
        ("seed_fixture", JsonValue::Null),
        ("derivative_order", n(0)?),
        ("scenario", s("forward")),
        ("obligation_ids", JsonValue::Array(vec![s("add-forward")])),
        (
            "required_checks",
            JsonValue::Array(vec![s("forward_values")]),
        ),
        (
            "mappings",
            JsonValue::Array(vec![JsonValue::pairs(&[
                ("engine_id", s("candidate")),
                ("operation", s("add")),
                ("overload", s("Tensor")),
                ("equivalence", s("direct")),
                ("recipe", artifact("recipe")?),
            ])?]),
        ),
        (
            "replay",
            s("train-station-validate replay --run run-v1 --case case-0 --check forward-values"),
        ),
    ])
}

fn tensor(name: &str) -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("name", s(name)),
        ("shape", JsonValue::Array(vec![n(2)?])),
        ("dtype", s("f32")),
        ("device", s("cpu")),
        ("base_id", s(name)),
        ("byte_offset", n(0)?),
        ("byte_strides", JsonValue::Array(vec![n(4)?])),
        ("leaf_id", s(name)),
        ("view_recipe", s("identity")),
    ])
}

fn validation(pass: bool) -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("case_id", s("case-0")),
        ("check_id", s("forward-values")),
        ("check_kind", s("forward_values")),
        ("targets", JsonValue::Array(vec![s("out-0")])),
        ("engine_ids", JsonValue::Array(vec![s("candidate")])),
        ("status", s(if pass { "pass" } else { "fail" })),
        ("reason", if pass { JsonValue::Null } else { s("mismatch") }),
        (
            "comparison",
            JsonValue::pairs(&[
                ("policy_id", s("f32-strict")),
                ("rtol", f(0.0)?),
                ("atol", f(0.0)?),
                ("relative_floor", f(1e-12)?),
                ("nan_policy", s("reject")),
                ("infinity_policy", s("reject")),
                ("signed_zero_policy", s("exact")),
                ("unused_gradient_policy", s("distinguish")),
                ("metrics", JsonValue::Array(vec![])),
                ("worst_index", JsonValue::Null),
            ])?,
        ),
        ("selected_paths", JsonValue::Array(vec![])),
        (
            "evidence",
            if pass {
                JsonValue::Array(vec![artifact("evidence-0")?])
            } else {
                JsonValue::Array(vec![])
            },
        ),
        (
            "replay",
            s("train-station-validate replay --run run-v1 --case case-0 --check forward-values"),
        ),
        ("max_ulp", JsonValue::Null),
        ("ulp_histogram", JsonValue::Null),
        ("bound_ratio_max", JsonValue::Null),
        ("invariance", JsonValue::Null),
        ("oracle_disagrees_with_libtorch", JsonValue::Null),
    ])
}

fn sample() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("case_id", s("case-0")),
        ("engine_id", s("candidate")),
        ("profile_id", s("cpu")),
        (
            "validation_references",
            JsonValue::Array(vec![JsonValue::pairs(&[
                ("run_id", s("run-v1")),
                ("record_id", s("result-0")),
            ])?]),
        ),
        ("experiment", s("timing")),
        (
            "scope",
            JsonValue::pairs(&[
                ("scope_id", s("forward_warm")),
                ("kind", s("forward_warm")),
                ("included_work", JsonValue::Array(vec![s("invoke")])),
                ("excluded_work", JsonValue::Array(vec![s("setup")])),
            ])?,
        ),
        ("sample_kind", s("throughput_block")),
        ("process_repeat", n(0)?),
        ("sample_index", n(0)?),
        ("iterations", n(1)?),
        ("isolation", s("fresh_process_per_repeat")),
        ("status", s("pass")),
        ("reason", JsonValue::Null),
        (
            "measurements",
            JsonValue::Array(vec![JsonValue::pairs(&[
                ("name", s("wall_time")),
                ("value", n(1000)?),
                ("quantity", s("absolute")),
                ("unit", s("nanoseconds")),
                ("source", s("monotonic")),
                ("scope", s("forward_warm")),
                ("phase", s("run")),
                ("quality", s("exact")),
                ("unavailable_reason", JsonValue::Null),
            ])?]),
        ),
        ("execution_evidence", artifact("exec")?),
        ("roofline", roofline()?),
    ])
}

fn roofline() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("flops", n(1)?),
        ("logical_bytes", n(4)?),
        ("issued_bytes", n(8)?),
        ("modeled_cache_bytes", n(4)?),
        ("modeled_dram_bytes", n(0)?),
        ("traffic_label", s("estimate")),
        ("traffic_assumption", s("selected path estimate")),
        ("arithmetic_intensity", f(0.25)?),
        ("attainable", f(1.0)?),
        ("attainable_unit", s("flops_per_second")),
        ("achieved_fraction", f(0.0)?),
        ("framework_overhead_ns", f(0.0)?),
        ("scaling_efficiency", JsonValue::Null),
        ("oracle_eligibility", s("ineligible")),
        ("oracle_reason", s("missing oracle verdict")),
        ("memory_level", s("dispatch_floor")),
        ("bandwidth_known", JsonValue::Bool(false)),
        ("peak_known", JsonValue::Bool(false)),
        ("roofline_efficient", JsonValue::Bool(false)),
    ])
}

fn summary() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("finished_at", s("2026-09-19T00:00:01Z")),
        ("completion", s("incomplete")),
        ("status", s("inconclusive")),
        ("reason", s("synthetic v1 fragment, not an oracle run")),
        ("parity", s("not_claimed")),
        (
            "coverage",
            JsonValue::pairs(&[
                ("required", n(1)?),
                ("passed", n(0)?),
                ("failed", n(0)?),
                ("unsupported", n(0)?),
                ("skipped", n(0)?),
                ("inconclusive", n(1)?),
                ("harness_errors", n(0)?),
                ("pending", n(0)?),
                ("workspace_divergence", n(0)?),
                ("allowed_midpoint", n(0)?),
                ("allowed_nonsmooth", n(0)?),
                ("ledger", artifact("coverage")?),
            ])?,
        ),
        ("statistics", JsonValue::Array(vec![])),
        ("performance_comparisons", JsonValue::Array(vec![])),
        ("artifacts", JsonValue::Array(vec![])),
    ])
}
