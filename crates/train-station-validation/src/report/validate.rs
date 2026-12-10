//! Schema envelope validation.
use crate::ValidationError;
use crate::report::codec::{JsonValue, SCHEMA_VERSION, parse_json};
use crate::report::fields::{
    closed_required, count, enum_str, expect_const, get, identifier, object_of, schema_error,
    strip_record,
};
use crate::report::outcomes::{sample_payload, summary_payload};
use crate::report::records::{case_payload, manifest, validation_payload};
pub(super) const ENVELOPE: &[&str] = &[
    "schema_version",
    "run_id",
    "record_id",
    "sequence",
    "kind",
    "payload",
];
pub(super) const STATUS: &[&str] = &[
    "pass",
    "fail",
    "unsupported",
    "skipped",
    "inconclusive",
    "harness_error",
];
pub(super) const CHECKS: &[&str] = &[
    "forward_structure",
    "forward_values",
    "vjp",
    "finite_difference",
    "analytic_identity",
    "higher_order",
    "expected_error",
    "alias",
    "gradient_state",
    "dispatch",
    "cache",
    "lifetime",
    "harness",
    "accuracy_oracle",
    "gradient_oracle",
    "canonical_invariance",
];

/// Validates one JSONL record: closed objects, types, enums, bounds, and conditionals.
pub fn validate_jsonl_record_schema(bytes: &[u8]) -> Result<(), ValidationError> {
    validate_record(&parse_json(strip_record(bytes))?)
}

pub(super) fn validate_record(value: &JsonValue) -> Result<(), ValidationError> {
    let object = object_of(value)?;
    closed_required(object, ENVELOPE)?;
    expect_const(get(object, "schema_version")?, SCHEMA_VERSION)?;
    identifier(get(object, "run_id")?)?;
    identifier(get(object, "record_id")?)?;
    count(get(object, "sequence")?)?;

    let kind = enum_str(
        get(object, "kind")?,
        &[
            "run_manifest",
            "case_definition",
            "validation_result",
            "benchmark_sample",
            "run_summary",
        ],
    )?;

    let payload = object_of(get(object, "payload")?)?;
    match kind {
        "run_manifest" => manifest(payload),
        "case_definition" => case_payload(payload),
        "validation_result" => validation_payload(payload),
        "benchmark_sample" => sample_payload(payload),
        "run_summary" => summary_payload(payload),
        _ => Err(schema_error("unsupported kind")),
    }
}
