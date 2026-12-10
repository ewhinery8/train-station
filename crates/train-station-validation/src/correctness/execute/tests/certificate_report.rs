//! Actual raw native-error certificate emission; this smoke never claims full seed coverage.

use super::fixture;
use crate::correctness::certificates::{CertificateAuthority, verify_report_exception};
use crate::correctness::derivatives::encoded_f32;
use crate::correctness::execute::generic::vjp_rows;
use crate::correctness::report::{ReportProvenance, ReportWriter, ResultWrite};
use crate::correctness::{CheckKind, CheckStatus, ComparisonPolicy, CoverageCounts};
use crate::report::{JsonValue, parse_json, validate_jsonl_report};
use crate::worker::{BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings};

#[test]
#[ignore = "requires explicit immutable candidate/reference role cohort; real VJP/report smoke"]
fn actual_certificate_keeps_raw_failure_and_emits_schema_valid_evidence() {
    let root = std::path::PathBuf::from(std::env::var("TS_VALIDATION_PHASE_A_COHORT").unwrap());
    let output = root.join("certified-native-error-report");

    let spawn = |role, name| {
        let mut worker = IsolatedWorker::spawn(
            &root.join(name),
            WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap(),
        )
        .unwrap();
        worker.handshake(role).unwrap();
        worker
    };

    let mut candidate = spawn(WorkerRole::Candidate, "train-station-candidate");
    let mut reference = Some(spawn(WorkerRole::Reference, "train-station-reference"));
    let mut writer = report_writer(&root, &output);
    let authority = CertificateAuthority::capture(&output).unwrap();

    let mut case = crate::correctness::cases::seed_cases_for("pow", false)
        .unwrap()
        .into_iter()
        .find(|case| !case.gap && case.seed.is_some())
        .unwrap();
    case.case_id = "certified-negative-unit-base-smoke".to_string();
    case.scenario = "exact-negative-unit-base".to_string();
    case.fixture = base_only_fixture();
    case.attributes.clear();
    case.checks = vec![CheckKind::Vjp];
    case.force_path = None;
    case.seed = Some(vec![1.0]);

    writer.write_manifest().unwrap();
    writer.write_case(&case).unwrap();

    let outputs = [encoded_f32(vec![1], &[1.0])];
    let rows = vjp_rows(
        (&mut candidate, &mut reference),
        (&case, Some(&authority)),
        (case.fixture.encode().unwrap(), &[1.0], &outputs),
    )
    .unwrap();
    let row = &rows[0];
    assert_eq!(row.status, CheckStatus::Fail);
    assert!(row.certified.is_some());

    writer
        .write_result(ResultWrite {
            case_id: &case.case_id,
            check_id: "certified-negative-unit-base-smoke-vjp",
            kind: row.kind,
            status: row.status,
            reason: row.reason.as_deref(),
            comparison: row.comparison.as_ref(),
            paths: &row.paths,
            policy: ComparisonPolicy::F32_IEEE,
            evidence: &row.evidence,
            accuracy: None,
            certified: row.certified.as_ref(),
        })
        .unwrap();

    writer
        .write_summary(
            CoverageCounts::tally((1, 0), (0, 0, 0, 0), (0, 1)),
            (
                (false, false),
                "report smoke only; full correctness seed not claimed",
            ),
        )
        .unwrap();

    let bytes = std::fs::read(output.join("report.incomplete.jsonl")).unwrap();
    validate_jsonl_report(&bytes).unwrap();

    let records: Vec<_> = bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| parse_json(line).unwrap())
        .collect();

    let payload = |kind| {
        records
            .iter()
            .find_map(|value| {
                let object = value.as_object()?;
                (object.get("kind")?.as_str()? == kind)
                    .then(|| object.get("payload").unwrap().as_object().unwrap())
            })
            .unwrap()
    };

    assert!(
        verify_report_exception(
            &output,
            payload("case_definition"),
            payload("validation_result")
        )
        .unwrap()
        .is_some()
    );

    assert_eq!(
        payload("validation_result").get("status"),
        Some(&JsonValue::String("fail".to_string()))
    );
}

fn base_only_fixture() -> crate::Fixture {
    let fixture = fixture(&[-1.0], Some(33554432.0), true);
    let mut inputs = fixture.tensors().to_vec();
    let exponent = &inputs[1];
    inputs[1] = crate::FixtureTensor::new(
        exponent.name(),
        crate::TensorLayout {
            shape: exponent.shape().to_vec(),
            byte_strides: exponent.byte_strides().to_vec(),
            byte_offset: exponent.byte_offset(),
        },
        crate::TensorIdentity {
            base_id: exponent.base_id().to_string(),
            leaf_id: None,
            view_recipe: exponent.view_recipe().clone(),
        },
    );
    crate::Fixture::new(fixture.bases().to_vec(), inputs)
}

fn report_writer(root: &std::path::Path, output: &std::path::Path) -> ReportWriter {
    ReportWriter::create(
        output.to_path_buf(),
        "certified-native-error-smoke".to_string(),
        ReportProvenance {
            profile_id: "release-cpu".to_string(),
            candidate: root.join("train-station-candidate"),
            reference: Some(root.join("train-station-reference")),
            oracle_complete: true,
        },
    )
    .unwrap()
}

#[test]
#[ignore = "requires immutable native cohort; publishes and minimizes a real stored failure"]
fn stored_raw_native_failure_replays_and_minimizes_without_changing_topology() {
    let root = std::path::PathBuf::from(std::env::var("TS_VALIDATION_PHASE_A_COHORT").unwrap());

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let output = root.join(format!("raw-failure-report-{stamp}"));

    let mut writer = report_writer(&root, &output);

    let mut case = crate::correctness::cases::seed_cases_for("pow", false)
        .unwrap()
        .into_iter()
        .find(|case| !case.gap && case.seed.is_some())
        .unwrap();
    case.case_id = "negative-unit-base-replay".into();
    case.scenario = "exact-negative-unit-base".into();
    case.fixture = base_only_fixture();
    case.attributes.clear();
    case.checks = vec![CheckKind::Vjp];
    case.force_path = None;
    case.seed = Some(vec![1.0]);
    case.obligation_ids = vec![case.case_id.clone()];

    // This deliberately failing one-case experiment does not claim shipping-seed coverage.
    std::fs::write(
        output.join("ledger.txt"),
        format!("v5-obligations\n{} vjp\n", case.case_id),
    )
    .unwrap();
    writer.write_manifest().unwrap();
    writer.write_case(&case).unwrap();

    let spawn = |role, name| {
        let mut worker = IsolatedWorker::spawn(
            &root.join(name),
            WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap(),
        )
        .unwrap();
        worker.handshake(role).unwrap();
        worker
    };

    let mut candidate = spawn(WorkerRole::Candidate, "train-station-candidate");
    let mut reference = Some(spawn(WorkerRole::Reference, "train-station-reference"));

    let rows = vjp_rows(
        (&mut candidate, &mut reference),
        (&case, None),
        (
            case.fixture.encode().unwrap(),
            &[1.0],
            &[encoded_f32(vec![1], &[1.0])],
        ),
    )
    .unwrap();

    let row = &rows[0];
    assert_eq!(row.status, CheckStatus::Fail);
    let check = "negative-unit-base-replay-vjp";

    writer
        .write_result(ResultWrite {
            case_id: &case.case_id,
            check_id: check,
            kind: row.kind,
            status: row.status,
            reason: row.reason.as_deref(),
            comparison: row.comparison.as_ref(),
            paths: &row.paths,
            policy: ComparisonPolicy::F32_IEEE,
            evidence: &row.evidence,
            accuracy: None,
            certified: None,
        })
        .unwrap();

    writer
        .write_summary(
            CoverageCounts::tally((1, 0), (1, 0, 0, 0), (0, 0)),
            (
                (true, false),
                "deliberate bounded raw native mismatch; no exception applied",
            ),
        )
        .unwrap();

    crate::report::input::pad_test_report(&output.join("report.incomplete.jsonl"));
    writer.finish().unwrap();
    candidate.shutdown().unwrap();
    reference.as_mut().unwrap().shutdown().unwrap();

    let replay = root.join(format!("raw-failure-replay-{stamp}"));
    crate::report::replay::run(crate::report::replay::ReplayRequest {
        run: output,
        case: case.case_id,
        check: check.into(),
        candidate: root.join("train-station-candidate"),
        reference: root.join("train-station-reference"),
        output: replay.clone(),
        minimize: true,
    })
    .unwrap();

    let original =
        crate::Fixture::decode(&std::fs::read(replay.join("original.fixture.bin")).unwrap())
            .unwrap();
    let minimized =
        crate::Fixture::decode(&std::fs::read(replay.join("minimized.fixture.bin")).unwrap())
            .unwrap();

    assert_eq!(original.tensors(), minimized.tensors());
    assert_eq!(original.output_ordinals(), minimized.output_ordinals());
    assert!(
        std::fs::read_to_string(replay.join("replay.txt"))
            .unwrap()
            .contains("status=fail")
    );
}
