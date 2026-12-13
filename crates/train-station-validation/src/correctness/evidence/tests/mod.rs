use super::verify_artifacts;
use crate::correctness::report::{ReportProvenance, ReportWriter, ResultWrite};
use crate::correctness::{CheckKind, CheckStatus, ComparisonPolicy, CoverageCounts};
use crate::report::bundle::{load_records, payload, string};
use crate::report::verify_bundle;

#[test]
fn full_seed_sized_report_keeps_artifact_verification_bounded() {
    let directory = std::env::temp_dir().join(format!("full-seed-report-{}", std::process::id()));
    let libtorch = std::env::temp_dir().join(format!("full-seed-libtorch-{}", std::process::id()));
    let _install = crate::worker::reference_provenance::tests::FixtureInstall::new(&libtorch);
    let mut writer = ReportWriter::create(
        directory.clone(),
        "synthetic-large-ingestion-only".into(),
        ReportProvenance {
            profile_id: "release-cpu".into(),
            candidate: std::env::current_exe().unwrap(),
            reference: None,
            oracle_complete: false,
        },
    )
    .unwrap();

    let mut case = crate::correctness::cases::seed_cases_for("add", false)
        .unwrap()
        .into_iter()
        .find(|case| !case.gap)
        .unwrap();
    case.obligation_ids = vec!["synthetic-ingestion".into()];
    case.checks = vec![CheckKind::ForwardValues];

    std::fs::write(
        directory.join("ledger.txt"),
        b"v5-obligations\nsynthetic-ingestion forward_values\n",
    )
    .unwrap();
    writer.write_manifest().unwrap();
    writer.write_case(&case).unwrap();
    writer
        .write_result(ResultWrite {
            case_id: &case.case_id,
            check_id: "synthetic-ingestion-result",
            kind: CheckKind::ForwardValues,
            status: CheckStatus::Pass,
            reason: None,
            comparison: None,
            paths: &[],
            policy: ComparisonPolicy::F32_IEEE,
            evidence: b"synthetic ingestion fixture; not oracle evidence",
            accuracy: None,
            certified: None,
        })
        .unwrap();

    let path = directory.join("report.incomplete.jsonl");
    crate::report::input::pad_test_report(&path);
    assert!(path.metadata().unwrap().len() > 128 * 1024 * 1024);
    verify_artifacts(&directory).unwrap();

    writer
        .write_summary(
            CoverageCounts::tally((1, 1), (0, 0, 0, 0), (0, 0)),
            ((true, true), "synthetic ingestion only"),
        )
        .unwrap();
    writer.finish().unwrap();
    verify_bundle(&directory).unwrap();

    let records = load_records(&directory.join("report.jsonl")).unwrap();
    assert_eq!(records.len(), 4);
    assert_eq!(
        string(payload(&records[1]).unwrap(), "case_id").unwrap(),
        case.case_id
    );

    let fixture = payload(&records[1])
        .unwrap()
        .get("fixture")
        .unwrap()
        .as_object()
        .unwrap()
        .get("path")
        .unwrap()
        .as_str()
        .unwrap();
    let fixture = directory.join(fixture);

    refuse_damaged_report(&directory, &fixture);
    std::fs::remove_dir_all(directory).unwrap();
    std::fs::remove_dir_all(libtorch).unwrap();
}

fn refuse_damaged_report(directory: &std::path::Path, fixture: &std::path::Path) {
    let original = std::fs::read(fixture).unwrap();
    std::fs::write(fixture, b"corrupt").unwrap();

    assert!(
        verify_artifacts(directory)
            .unwrap_err()
            .message()
            .contains("size/checksum")
    );
    std::fs::remove_file(fixture).unwrap();
    assert!(verify_bundle(directory).is_err());
    std::fs::write(fixture, original).unwrap();

    let path = directory.join("report.jsonl");
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(8).unwrap();
    assert!(verify_bundle(directory).is_err());
    file.set_len(crate::report::input::MAX_REPORT_BYTES + 1)
        .unwrap();
    assert!(
        verify_artifacts(directory)
            .unwrap_err()
            .message()
            .contains("byte budget")
    );
}

#[test]
fn placeholder_evidence_cannot_complete_a_run() {
    let directory =
        std::env::temp_dir().join(format!("train-station-evidence-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("evidence.txt"), b"placeholder").unwrap();
    std::fs::write(
        directory.join("report.jsonl"),
        br#"{"artifact_id":"fixture","path":"evidence.txt","format":"txt","byte_length":8}"#,
    )
    .unwrap();

    assert!(
        verify_artifacts(&directory)
            .unwrap_err()
            .message()
            .contains("sha256")
    );

    std::fs::write(directory.join("report.jsonl"), br#"{"artifact_id":"fixture","path":"evidence.txt","format":"txt","byte_length":8,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#).unwrap();
    assert!(
        verify_artifacts(&directory)
            .unwrap_err()
            .message()
            .contains("size/checksum")
    );

    std::fs::remove_dir_all(directory).unwrap();
}
