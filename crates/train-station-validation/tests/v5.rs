//! Memory lifecycle bundles and their adversarial acceptance boundaries.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station_validation::ValidationErrorKind;
use train_station_validation::report::{JsonValue, parse_json, verify_bundle, write_json};
use train_station_validation::worker::file_sha256;

static NEXT: AtomicUsize = AtomicUsize::new(0);
fn fresh(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "v5-{label}-{}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
fn file_digest_streams_known_vectors_and_observes_replaced_contents() {
    let directory = fresh("digest");
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("worker with spaces.bin");

    for (bytes, expected) in [
        (
            Vec::new(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc".to_vec(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            vec![b'a'; 1_000_000],
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        ),
    ] {
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(file_sha256(&path).unwrap(), expected);
    }

    std::fs::remove_dir_all(&directory).unwrap();
    let error = file_sha256(&path).unwrap_err();
    assert_eq!(error.kind(), ValidationErrorKind::Codec);
    assert!(error.message().contains("worker with spaces.bin"));
}

fn memory(label: &str) -> PathBuf {
    let path = fresh(label);
    let output = Command::new(env!("CARGO_BIN_EXE_train-station-validate"))
        .args([
            "benchmark",
            "--memory",
            "--cases",
            "tiny",
            "--policies",
            "scratch",
            "--workers",
            "1",
            "--output",
        ])
        .arg(&path)
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    verify_bundle(&path).unwrap();

    path
}

fn edit_report(path: &Path, mut edit: impl FnMut(&mut Vec<JsonValue>)) {
    let bytes = std::fs::read(path.join("report.jsonl")).unwrap();
    let mut records: Vec<_> = bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| parse_json(line).unwrap())
        .collect();

    edit(&mut records);

    let mut bytes = Vec::new();
    for record in &records {
        write_json(record, &mut bytes).unwrap();
        bytes.push(b'\n');
    }
    std::fs::write(path.join("report.jsonl"), bytes).unwrap();
}

fn set(object: &mut JsonValue, name: &str, replacement: JsonValue) {
    let mut fields = object.as_object().unwrap().fields().to_vec();
    fields.iter_mut().find(|(key, _)| key == name).unwrap().1 = replacement;
    *object = JsonValue::object(fields).unwrap();
}

#[test]
fn memory_command_has_all_phases_and_immutable_publication() {
    let path = memory("complete");
    assert!(!path.join("report.incomplete.jsonl").exists());
    let bytes = std::fs::read_to_string(path.join("report.jsonl")).unwrap();

    for phase in [
        "startup",
        "post_setup",
        "pre_phase",
        "phase_peak",
        "post_drop",
        "post_quiescence",
        "post_runtime_destruction",
        "sustained_small",
        "regrowth",
    ] {
        assert!(bytes.contains(phase), "{phase}");
    }

    assert!(bytes.contains("sampled_lower_bound"));
    assert!(bytes.contains("unavailable_reason"));
    assert!(train_station_validation::report::ReportFile::create(&path).is_err());
}

#[test]
fn missing_terminal_summary_is_incomplete() {
    let path = memory("no-summary");
    edit_report(&path, |records| {
        records.pop();
    });
    assert!(verify_bundle(&path).is_err());
}

#[test]
fn forged_but_balanced_coverage_is_rejected() {
    let path = memory("forged-count");
    edit_report(&path, |records| {
        let summary = records.last_mut().unwrap();
        let mut payload = summary.as_object().unwrap().get("payload").unwrap().clone();
        let mut coverage = payload
            .as_object()
            .unwrap()
            .get("coverage")
            .unwrap()
            .clone();
        let two = parse_json(b"2").unwrap();
        set(&mut coverage, "required", two.clone());
        set(&mut coverage, "passed", two);
        set(&mut payload, "coverage", coverage);
        set(summary, "payload", payload);
    });
    assert!(verify_bundle(&path).is_err());
}

#[test]
fn invented_workspace_divergence_is_rejected() {
    let path = memory("divergence");
    edit_report(&path, |records| {
        let summary = records.last_mut().unwrap();
        let mut payload = summary.as_object().unwrap().get("payload").unwrap().clone();
        let mut coverage = payload
            .as_object()
            .unwrap()
            .get("coverage")
            .unwrap()
            .clone();
        set(
            &mut coverage,
            "workspace_divergence",
            parse_json(b"1").unwrap(),
        );
        set(&mut payload, "coverage", coverage);
        set(summary, "payload", payload);
    });
    assert!(verify_bundle(&path).is_err());
}

#[test]
fn changed_artifact_bytes_are_rejected() {
    let path = memory("digest");
    let fixture = path.join("fixture-tiny-scratch-r0.bin");
    let mut bytes = std::fs::read(&fixture).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(fixture, bytes).unwrap();

    assert!(verify_bundle(&path).is_err());
}

#[cfg(unix)]
#[test]
fn artifact_symlink_escape_is_rejected() {
    let path = memory("symlink");
    let fixture = path.join("fixture-tiny-scratch-r0.bin");
    let outside = fresh("outside");
    std::fs::rename(&fixture, &outside).unwrap();
    std::os::unix::fs::symlink(&outside, fixture).unwrap();

    assert!(verify_bundle(&path).is_err());
}

#[test]
fn absent_phase_cannot_hide_behind_a_summary() {
    let path = memory("phase");
    edit_report(&path, |records| {
        records.retain(|record| {
            !record
                .as_object()
                .unwrap()
                .get("payload")
                .unwrap()
                .as_object()
                .unwrap()
                .get("measurements")
                .and_then(JsonValue::as_array)
                .is_some_and(|metrics| {
                    metrics.iter().any(|metric| {
                        metric
                            .as_object()
                            .unwrap()
                            .get("phase")
                            .and_then(JsonValue::as_str)
                            == Some("post_quiescence")
                    })
                })
        })
    });
    assert!(verify_bundle(&path).is_err());
}

#[test]
fn minimization_preserves_alias_topology_and_never_accepts_an_inconclusive() {
    use train_station_validation::worker::seed_add_fixture;
    let fixture = seed_add_fixture();
    let original = fixture.encode().unwrap();

    let unchanged =
        train_station_validation::report::replay::minimize(&fixture, |_| false).unwrap();
    assert_eq!(unchanged.encode().unwrap(), original);

    let minimized = train_station_validation::report::replay::minimize(&fixture, |_| true).unwrap();
    assert_eq!(minimized.tensors(), fixture.tensors());
    assert_eq!(minimized.output_ordinals(), fixture.output_ordinals());

    for (before, after) in fixture.bases().iter().zip(minimized.bases()) {
        assert_eq!(before.id(), after.id());
        assert_eq!(before.shape(), after.shape());
        assert_eq!(before.dtype(), after.dtype());
        assert_eq!(before.bytes().len(), after.bytes().len());
        assert!(after.bytes().iter().all(|byte| *byte == 0));
    }
}

#[test]
fn interrupted_publisher_keeps_an_incomplete_file() {
    let path = fresh("interrupted");
    let writer = train_station_validation::report::ReportFile::create(&path).unwrap();
    assert!(writer.finish().is_err());
    assert!(path.join("report.incomplete.jsonl").exists());
    assert!(!path.join("report.jsonl").exists());
}

#[test]
fn derived_statistics_require_compatible_raw_units_and_values() {
    let path = memory("statistics");
    edit_report(&path, |records| {
        let sample = records
            .iter()
            .find(|record| {
                record
                    .as_object()
                    .unwrap()
                    .get("kind")
                    .and_then(JsonValue::as_str)
                    == Some("benchmark_sample")
            })
            .unwrap();

        let sample_id = sample
            .as_object()
            .unwrap()
            .get("record_id")
            .unwrap()
            .as_str()
            .unwrap();

        let measurements = sample
            .as_object()
            .unwrap()
            .get("payload")
            .unwrap()
            .as_object()
            .unwrap()
            .get("measurements")
            .unwrap()
            .as_array()
            .unwrap();

        let rss = measurements
            .iter()
            .filter_map(JsonValue::as_object)
            .find(|measurement| {
                measurement.get("name").and_then(JsonValue::as_str) == Some("process_rss")
            })
            .unwrap()
            .get("value")
            .unwrap()
            .as_number()
            .unwrap()
            .as_integer()
            .unwrap();

        let stat = parse_json(format!(r#"{{"case_id":"tiny-scratch-r0","engine_id":"candidate","profile_id":"memory-cpu","scope_id":"memory_lifecycle","metric":"process_rss","unit":"bytes","sample_record_ids":["{sample_id}"],"process_repeats":1,"block_count":1,"median":{rss},"first_quartile":{rss},"third_quartile":{rss},"confidence_interval":null,"interval_reason":"one independent process","method":"median of per-repeat block medians","clock_source":"std::time::Instant","aggregation":"process_repeats","bootstrap_seed":1,"resample_count":1}}"#).as_bytes()).unwrap();

        let summary = records.last_mut().unwrap();
        let mut payload = summary.as_object().unwrap().get("payload").unwrap().clone();
        set(&mut payload, "statistics", JsonValue::Array(vec![stat]));
        set(summary, "payload", payload);
    });

    verify_bundle(&path).unwrap();

    edit_report(&path, |records| {
        let summary = records.last_mut().unwrap();
        let mut payload = summary.as_object().unwrap().get("payload").unwrap().clone();

        let mut stat = payload
            .as_object()
            .unwrap()
            .get("statistics")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .clone();

        set(&mut stat, "unit", JsonValue::String("count".into()));
        set(&mut payload, "statistics", JsonValue::Array(vec![stat]));
        set(summary, "payload", payload);
    });

    assert!(verify_bundle(&path).is_err());
}

#[test]
fn reported_alias_metadata_must_match_fixture_bytes() {
    let path = memory("metadata");
    edit_report(&path, |records| {
        let case = records
            .iter_mut()
            .find(|record| {
                record
                    .as_object()
                    .unwrap()
                    .get("kind")
                    .and_then(JsonValue::as_str)
                    == Some("case_definition")
            })
            .unwrap();

        let mut payload = case.as_object().unwrap().get("payload").unwrap().clone();

        let mut inputs = payload
            .as_object()
            .unwrap()
            .get("inputs")
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec();

        set(
            &mut inputs[0],
            "base_id",
            JsonValue::String("forged-alias".into()),
        );
        set(&mut payload, "inputs", JsonValue::Array(inputs));
        set(case, "payload", payload);
    });
    assert!(verify_bundle(&path).is_err());
}

#[test]
fn nested_supporting_artifact_cannot_escape_the_bundle() {
    let path = memory("nested-path");
    let bytes = br#"{"artifact_id":"escape","path":"../outside","format":"bin","byte_length":1,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}"#;

    let nested = path.join("nested.json");
    std::fs::write(&nested, bytes).unwrap();
    let hash = file_sha256(&nested).unwrap();

    edit_report(&path, |records| {
        let result = records
            .iter_mut()
            .find(|record| {
                record
                    .as_object()
                    .unwrap()
                    .get("kind")
                    .and_then(JsonValue::as_str)
                    == Some("validation_result")
            })
            .unwrap();

        let mut payload = result.as_object().unwrap().get("payload").unwrap().clone();
        let mut evidence = payload
            .as_object()
            .unwrap()
            .get("evidence")
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec();

        evidence.push(parse_json(format!(r#"{{"artifact_id":"nested","path":"nested.json","format":"json","byte_length":{},"sha256":"{hash}"}}"#, bytes.len()).as_bytes()).unwrap());
        set(&mut payload, "evidence", JsonValue::Array(evidence));
        set(result, "payload", payload);
    });

    assert!(
        verify_bundle(&path)
            .unwrap_err()
            .message()
            .contains("artifact path escape")
    );
}
