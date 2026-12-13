//! Regression gates for untrusted records and caller-built JSON.
use super::super::{JsonRecord, RecordHeader, RecordKind, write_jsonl_record};
use crate::report::codec::parse_json_with;
use crate::report::tests::synthetic_run;
use crate::report::{
    JsonValue, parse_json, validate_jsonl_record_schema, validate_jsonl_report, write_json,
};
use crate::worker::ProtocolLimits;

#[test]
fn exact_counts_unicode_and_decode_limits() {
    for raw in [
        "1.00000000000000001",
        "9007199254740990.1",
        "1e-999",
        "9007199254740992",
    ] {
        assert_eq!(
            parse_json(raw.as_bytes())
                .unwrap()
                .as_number()
                .unwrap()
                .as_integer(),
            None,
            "{raw}"
        );
    }

    for (raw, expected) in [
        ("1e2", 100),
        ("1000e-3", 1),
        ("-0e-999", 0),
        ("9007199254740991.0", 9007199254740991),
    ] {
        assert_eq!(
            parse_json(raw.as_bytes())
                .unwrap()
                .as_number()
                .unwrap()
                .as_integer(),
            Some(expected)
        );
    }

    assert_eq!(
        parse_json(br#""\uD83D\uDE80""#).unwrap().as_str(),
        Some("🚀")
    );
    assert!(parse_json(br#""\uD83D\u0041""#).is_err());

    for raw in [br#""a""#.as_slice(), b"[0]", b"{\"a\":0}"] {
        assert!(parse_json_with(raw, ProtocolLimits::DEFAULT.with_max_decoded_alloc(0)).is_err());
    }
    assert!(parse_json_with(b"   null", ProtocolLimits::new(4)).is_err());

    for value in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1)] {
        let value = JsonValue::Number(super::super::JsonNumber::float(value).unwrap());
        let mut encoded = Vec::new();
        write_json(&value, &mut encoded).unwrap();
        assert_eq!(
            parse_json(&encoded)
                .unwrap()
                .as_number()
                .unwrap()
                .as_float(),
            value.as_number().unwrap().as_float()
        );
    }

    assert!(parse_json(br#"{"duplicate":0,"duplicate":1}"#).is_err());
}

#[test]
fn invalid_writes_are_rejected_before_output() {
    let mut output = Vec::new();
    let invalid = JsonRecord::new(
        RecordHeader::new("run", "record", 0),
        RecordKind::RunSummary,
        JsonValue::Null,
    );
    assert!(write_jsonl_record(&mut output, &invalid).is_err());
    assert!(output.is_empty());

    let huge_sequence = JsonRecord::new(
        RecordHeader::new("run", "record", u64::MAX),
        RecordKind::RunSummary,
        JsonValue::Null,
    );
    assert!(huge_sequence.to_value().is_err());

    let mut nested = JsonValue::Null;
    for _ in 0..65 {
        nested = JsonValue::Array(vec![nested]);
    }

    assert!(write_json(&nested, &mut output).is_err());
    assert!(output.is_empty());
}

#[test]
fn optional_fields_and_dates_obey_schema() {
    let records = synthetic_run().unwrap();
    let manifest = line(&records[0]);

    let malformed = manifest.replacen(
        "\"role\":\"candidate\"",
        "\"role\":\"candidate\",\"reference_distribution\":false",
        1,
    );
    assert!(validate_jsonl_record_schema(malformed.as_bytes()).is_err());

    let sample = line(&records[3]);
    let malformed = sample.replace(
        "\"quality\":\"exact\"",
        "\"quality\":\"exact\",\"sampling_interval_nanoseconds\":0",
    );
    assert!(validate_jsonl_record_schema(malformed.as_bytes()).is_err());

    for date in [
        "2026-02-30T00:00:00Z",
        "2026-09-19T25:00:00Z",
        "abcd-ef-ghTij:kl:mnZ",
        "2026-09-19T00:00:00+01:99",
    ] {
        assert!(
            validate_jsonl_record_schema(manifest.replace("2026-09-19T00:00:00Z", date).as_bytes())
                .is_err()
        );
    }

    let case = line(&records[1]);
    assert!(
        validate_jsonl_record_schema(
            case.replace("\"byte_offset\":0", "\"byte_offset\":\"\"")
                .as_bytes()
        )
        .is_err()
    );
}

#[test]
fn report_rejects_duplicate_envelopes_and_unknown_manifest_references() {
    let records = synthetic_run().unwrap();
    let lines: Vec<_> = records.iter().map(line).collect();
    let original = lines.concat();
    validate_jsonl_report(original.as_bytes()).unwrap();

    let repeated_manifest = format!(
        "{}{}{}",
        lines[0],
        lines[0]
            .replace("manifest-0", "manifest-1")
            .replace("\"sequence\":0", "\"sequence\":1"),
        lines[1..].concat()
    );
    assert!(validate_jsonl_report(repeated_manifest.as_bytes()).is_err());

    let early_summary = format!(
        "{}{}{}",
        lines[..2].concat(),
        lines[4]
            .replace("summary-0", "early-summary")
            .replace("\"sequence\":4", "\"sequence\":2"),
        lines[2..].concat()
    );
    assert!(validate_jsonl_report(early_summary.as_bytes()).is_err());

    let unknown = original.replace("\"profile_id\":\"cpu\"", "\"profile_id\":\"unknown\"");
    // Leave the manifest's declaration intact while changing its uses.
    let unknown = unknown.replacen("\"profile_id\":\"unknown\"", "\"profile_id\":\"cpu\"", 1);
    assert!(validate_jsonl_report(unknown.as_bytes()).is_err());

    let future_case = format!(
        "{}{}{}{}",
        lines[0],
        lines[2].replace("\"sequence\":2", "\"sequence\":1"),
        lines[1].replace("\"sequence\":1", "\"sequence\":2"),
        lines[3..].concat()
    );
    assert!(validate_jsonl_report(future_case.as_bytes()).is_err());
}

#[test]
fn complete_report_requires_declared_checks_and_unique_obligations() {
    let records = synthetic_run().unwrap();
    let lines: Vec<_> = records.iter().map(line).collect();

    let missing = format!(
        "{}{}{}{}{}",
        lines[0],
        lines[1].replace(
            "\"required_checks\":[\"forward_values\"]",
            "\"required_checks\":[\"forward_values\",\"vjp\"]"
        ),
        lines[2],
        lines[3],
        lines[4].replace(
            "\"completion\":\"incomplete\"",
            "\"completion\":\"complete\""
        )
    );
    assert!(validate_jsonl_report(missing.as_bytes()).is_err());

    let duplicate = format!(
        "{}{}{}{}{}",
        lines[0],
        lines[1].replace(
            "\"obligation_ids\":[\"add-forward\"]",
            "\"obligation_ids\":[\"add-forward\",\"add-forward\"]"
        ),
        lines[2],
        lines[3],
        lines[4]
    );
    assert!(validate_jsonl_report(duplicate.as_bytes()).is_err());
}

#[test]
fn distinct_fixture_cases_can_witness_the_same_obligation() {
    let records = synthetic_run().unwrap();
    let lines: Vec<_> = records.iter().map(line).collect();
    let mut report = lines[0].clone();
    for fixture in 0..3 {
        let case = format!("fixture-{fixture}");
        report.push_str(&lines[1].replace("case-0", &case).replace(
            "\"sequence\":1",
            &format!("\"sequence\":{}", 1 + 2 * fixture),
        ));
        report.push_str(
            &lines[2]
                .replace("case-0", &case)
                .replace("result-0", &format!("result-{fixture}"))
                .replace("forward-values", &format!("forward-values-{fixture}"))
                .replace(
                    "\"sequence\":2",
                    &format!("\"sequence\":{}", 2 + 2 * fixture),
                ),
        );
    }

    report.push_str(
        &lines[4]
            .replace("\"sequence\":4", "\"sequence\":7")
            .replace(
                "\"completion\":\"incomplete\"",
                "\"completion\":\"complete\"",
            ),
    );

    validate_jsonl_report(report.as_bytes()).unwrap();
    let missing = report.replacen(
        "\"check_kind\":\"forward_values\"",
        "\"check_kind\":\"vjp\"",
        1,
    );
    assert!(validate_jsonl_report(missing.as_bytes()).is_err());
}

fn line(record: &JsonRecord) -> String {
    let mut bytes = Vec::new();
    write_jsonl_record(&mut bytes, record).unwrap();
    String::from_utf8(bytes).unwrap()
}
