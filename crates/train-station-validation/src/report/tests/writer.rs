use super::super::{
    JsonNumber, JsonRecord, JsonValue, RecordHeader, RecordKind, write_jsonl_record,
};
use crate::report::validate_jsonl_record_schema;

#[test]
fn write_and_validate_validation_result() {
    let payload = sample_validation_payload(true).expect("payload");
    let record = JsonRecord::new(
        RecordHeader::new("run-v1", "result-0", 0),
        RecordKind::ValidationResult,
        payload,
    );

    let mut line = Vec::new();
    write_jsonl_record(&mut line, &record).expect("write");
    validate_jsonl_record_schema(&line).expect("schema");
}

fn sample_validation_payload(pass: bool) -> Result<JsonValue, crate::ValidationError> {
    let reason = if pass {
        JsonValue::Null
    } else {
        JsonValue::String("mismatch".to_string())
    };
    let evidence = if pass {
        JsonValue::Array(vec![artifact()?])
    } else {
        JsonValue::Array(vec![])
    };

    JsonValue::pairs(&[
        ("case_id", JsonValue::String("case-0".to_string())),
        ("check_id", JsonValue::String("forward-values".to_string())),
        (
            "check_kind",
            JsonValue::String("forward_values".to_string()),
        ),
        (
            "targets",
            JsonValue::Array(vec![JsonValue::String("out-0".to_string())]),
        ),
        (
            "engine_ids",
            JsonValue::Array(vec![JsonValue::String("candidate".to_string())]),
        ),
        (
            "status",
            JsonValue::String(if pass { "pass" } else { "fail" }.to_string()),
        ),
        ("reason", reason),
        ("comparison", comparison()?),
        ("selected_paths", JsonValue::Array(vec![])),
        ("evidence", evidence),
        (
            "replay",
            JsonValue::String(
                "train-station-validate replay --run run-v1 --case case-0 --check forward-values"
                    .to_string(),
            ),
        ),
        ("max_ulp", JsonValue::Null),
        ("ulp_histogram", JsonValue::Null),
        ("bound_ratio_max", JsonValue::Null),
        ("invariance", JsonValue::Null),
        ("oracle_disagrees_with_libtorch", JsonValue::Null),
    ])
}

fn artifact() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("artifact_id", JsonValue::String("evidence-0".to_string())),
        (
            "path",
            JsonValue::String("synthetic/evidence.bin".to_string()),
        ),
        ("format", JsonValue::String("bin".to_string())),
        ("byte_length", JsonValue::Number(JsonNumber::integer(4)?)),
    ])
}

fn comparison() -> Result<JsonValue, crate::ValidationError> {
    JsonValue::pairs(&[
        ("policy_id", JsonValue::String("f32-strict".to_string())),
        ("rtol", JsonValue::Number(JsonNumber::float(0.0)?)),
        ("atol", JsonValue::Number(JsonNumber::float(0.0)?)),
        (
            "relative_floor",
            JsonValue::Number(JsonNumber::float(1e-12)?),
        ),
        ("nan_policy", JsonValue::String("reject".to_string())),
        ("infinity_policy", JsonValue::String("reject".to_string())),
        ("signed_zero_policy", JsonValue::String("exact".to_string())),
        (
            "unused_gradient_policy",
            JsonValue::String("distinguish".to_string()),
        ),
        ("metrics", JsonValue::Array(vec![])),
        ("worst_index", JsonValue::Null),
    ])
}
