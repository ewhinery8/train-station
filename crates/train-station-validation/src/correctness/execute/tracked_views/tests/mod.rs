//! Exact native half-overlap regressions through the owning runtime checker.

use std::path::Path;

use crate::correctness::cases::tracked_views::cases;
use crate::correctness::report::{ReportProvenance, ReportWriter, ResultWrite};
use crate::correctness::{CheckKind, CheckStatus, ComparisonPolicy};
use crate::worker::{BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings};

fn worker(path: &Path, role: WorkerRole) -> IsolatedWorker {
    let settings = WorkerSettings::DEFAULT.with_timeout_milliseconds(120_000);
    let configuration = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
    let mut worker = IsolatedWorker::spawn(path, configuration).unwrap();
    worker.handshake(role).unwrap();
    worker
}

#[test]
#[ignore = "requires current isolated workers and a fresh TS90_UNFOLD_EVIDENCE directory"]
fn exact_half_overlap_and_cancellation_native_vjps_keep_every_required_check() {
    let required = |name| {
        std::path::PathBuf::from(
            std::env::var_os(name).unwrap_or_else(|| panic!("{name} is required")),
        )
    };

    let candidate_path = required("TS90_CANDIDATE_WORKER");
    let reference_path = required("TS90_REFERENCE_WORKER");
    let root = required("TS90_UNFOLD_EVIDENCE");
    assert!(!root.exists(), "evidence directory must be fresh");

    let mut candidate = worker(&candidate_path, WorkerRole::Candidate);
    let mut reference = worker(&reference_path, WorkerRole::Reference);
    let mut report = ReportWriter::create(
        root.clone(),
        "unfold-half-exact-runtime".into(),
        ReportProvenance {
            profile_id: "release-cpu".into(),
            candidate: candidate_path,
            reference: Some(reference_path),
            oracle_complete: true,
        },
    )
    .unwrap();

    report.write_manifest().unwrap();
    std::fs::write(
        root.join("reference-loaded-maps.txt"),
        reference.loader_maps().unwrap(),
    )
    .unwrap();

    let selected: Vec<_> = cases("unfold")
        .into_iter()
        .filter(|case| {
            case.derivative_order == 1
                && [
                    "tracked_view_f16_round_once_conflict",
                    "tracked_view_bf16_round_once_conflict",
                    "tracked_view_f16_tail",
                    "tracked_view_bf16_tail",
                ]
                .contains(&case.scenario.as_str())
        })
        .collect();
    assert_eq!(selected.len(), 4);

    let mut failed = Vec::new();
    let mut count = 0;
    let mut passed = 0;

    for case in selected {
        report.write_case(&case).unwrap();
        let checks = super::execute((&mut candidate, Some(&mut reference)), &case).unwrap();
        assert_eq!(
            checks.iter().map(|row| row.kind).collect::<Vec<_>>(),
            case.checks
        );
        for kind in [
            CheckKind::Vjp,
            CheckKind::GradientOracle,
            CheckKind::GradientState,
        ] {
            assert!(checks.iter().any(|row| row.kind == kind));
        }
        for check in checks {
            count += 1;
            passed += u64::from(check.status == CheckStatus::Pass);
            report
                .write_result(ResultWrite {
                    case_id: &case.case_id,
                    check_id: &format!("{}-{}-{}", case.case_id, case.path, check.kind.as_str()),
                    kind: check.kind,
                    status: check.status,
                    reason: check.reason.as_deref(),
                    comparison: check.comparison.as_ref(),
                    paths: &check.paths,
                    policy: ComparisonPolicy::I64,
                    evidence: &check.evidence,
                    accuracy: check.accuracy.as_ref(),
                    certified: None,
                })
                .unwrap();
            if check.status != CheckStatus::Pass {
                failed.push((case.case_id.clone(), check.kind, check.status, check.reason));
            }
        }
    }

    assert_eq!((count, passed), (12, 12));
    assert!(failed.is_empty(), "{failed:?}");

    // A component report cannot publish a verdict for the complete CLI ledger.
    drop(report);
    std::fs::OpenOptions::new()
        .write(true)
        .open(root.join("report.incomplete.jsonl"))
        .unwrap()
        .sync_all()
        .unwrap();
    std::fs::write(
        root.join("gate-counts.txt"),
        "cases=4 checks=12 failures=0\n",
    )
    .unwrap();
}
