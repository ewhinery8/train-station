#[test]
fn unknown_worker_measurements_are_schema_valid_unavailable_facts() {
    use crate::report::{JsonRecord, JsonValue, RecordHeader, RecordKind, write_jsonl_record};
    let mut row = super::super::tests::block();
    row.candidate_budget = 24;
    row.reference_budget = Some(24);
    let artifact = JsonValue::pairs(&[
        ("artifact_id", JsonValue::String("evidence".into())),
        ("path", JsonValue::String("evidence.txt".into())),
        ("format", JsonValue::String("txt".into())),
        ("byte_length", super::super::number(0).unwrap()),
        ("sha256", JsonValue::String("0".repeat(64))),
    ])
    .unwrap();
    let payload =
        super::super::sample_payload(&row, ("seed", &["validation".into()]), &artifact).unwrap();
    let objects = payload
        .as_object()
        .unwrap()
        .get("measurements")
        .unwrap()
        .as_array()
        .unwrap();
    let native = objects
        .iter()
        .find(|value| {
            value.as_object().unwrap().get("name").unwrap().as_str()
                == Some("reference_actual_workers")
        })
        .unwrap()
        .as_object()
        .unwrap();
    assert!(native.get("value").unwrap().is_null());
    assert_eq!(native.get("quality").unwrap().as_str(), Some("unavailable"));
    assert!(native.get("unavailable_reason").unwrap().as_str().is_some());
    let record = JsonRecord::new(
        RecordHeader::new("run", "sample", 0),
        RecordKind::BenchmarkSample,
        payload,
    );
    let mut output = Vec::new();
    write_jsonl_record(&mut output, &record).unwrap();
    assert!(!output.is_empty());
}
