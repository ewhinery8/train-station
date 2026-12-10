//! Exact native and independent sign gates for the frozen F32 lane-reduction divergence.

use std::path::{Path, PathBuf};

use super::{case_value_policy, forward_rows, run_case};
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::oracle::extrema::native_lane_outputs;
use crate::correctness::{CheckKind, CheckStatus, SeedCase, seed_cases_for};
use crate::worker::{EncodedTensor, PathId};

fn frozen_cases() -> Vec<SeedCase> {
    ["min", "max"]
        .into_iter()
        .flat_map(|family| seed_cases_for(family, true).unwrap())
        .filter(|case| {
            case.scenario == "lane_signed_zero" && case.derivative_order == 0 && !case.gap
        })
        .collect()
}

fn outputs(case: &SeedCase, value: f32) -> SplitOutcome {
    let (path, version) = case
        .force_path
        .as_ref()
        .map_or((case.path.as_str(), "1.0.0"), |(path, version)| {
            (path.as_str(), version.as_str())
        });
    SplitOutcome {
        outputs: vec![EncodedTensor::new(Vec::new(), value.to_le_bytes().to_vec())],
        grads: Vec::new(),
        paths: vec![PathId::new(path, version)],
    }
}

#[test]
fn frozen_lane_zero_gate_checks_each_sign_and_rejects_scope_changes() {
    use crate::correctness::oracle::{OracleStatus, score_forward};
    use crate::correctness::{EquivalenceKind, ObligationKind};

    let cases = frozen_cases();
    assert_eq!(cases.len(), 8);

    for case in cases {
        assert_eq!(
            case.equivalence,
            EquivalenceKind::WorkspaceDivergence.as_str()
        );
        assert_eq!(
            native_lane_outputs(&case).unwrap()[0].bytes(),
            0.0f32.to_le_bytes()
        );
        for (native, expected) in [
            (0.0f32, CheckStatus::Pass),
            (-0.0, CheckStatus::Fail),
            (f32::from_bits(1), CheckStatus::Fail),
            (1.0, CheckStatus::Fail),
            (f32::INFINITY, CheckStatus::Fail),
            (f32::NAN, CheckStatus::Fail),
        ] {
            let rows = forward_rows(&case, &outputs(&case, -0.0), Some(&outputs(&case, native)));
            assert_eq!(
                rows.iter()
                    .find(|row| row.kind == CheckKind::ForwardValues)
                    .unwrap()
                    .status,
                expected
            );
        }

        let mut input = vec![0.0f32; 33];
        input[0] = -0.0;
        for (candidate, expected) in [(-0.0, OracleStatus::Pass), (0.0, OracleStatus::Fail)] {
            assert_eq!(
                score_forward(
                    &case.family,
                    std::slice::from_ref(&input),
                    &[vec![33]],
                    &case.attributes,
                    &[candidate],
                    None
                )
                .status(),
                expected
            );
        }

        let mut altered = case.clone();
        altered.attributes.push(255);
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        altered.fixture = seed_cases_for(&case.family, false)
            .unwrap()
            .into_iter()
            .find(|source| source.scenario == "lane_width_33")
            .unwrap()
            .fixture;
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        altered.seed = Some(vec![1.0]);
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        altered.checks.pop();
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        if let Some((_, version)) = &mut altered.force_path {
            *version = "2.0.0".to_string();
            assert!(native_lane_outputs(&altered).is_none());
        }
    }

    let mut rows = Vec::new();
    crate::correctness::shipping_reduce::push_reductions(&mut rows);
    for row in rows
        .iter()
        .filter(|row| row.scenario() == "lane_signed_zero")
    {
        let expected = if matches!(row.family(), "min" | "max") {
            ObligationKind::WorkspaceDivergence
        } else {
            ObligationKind::SupportedDomain
        };
        assert_eq!(row.kind(), expected);
        assert!(row.kind().is_required());
    }
}

fn spawn(path: &Path, role: crate::worker::WorkerRole) -> crate::worker::IsolatedWorker {
    use crate::worker::{BackendKind, IsolatedWorker, WorkerConfiguration, WorkerSettings};

    let configuration = WorkerConfiguration::new(
        role,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT.with_timeout_milliseconds(120_000),
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(path, configuration).unwrap();
    worker.handshake(role).unwrap();
    worker
}

fn write_rows(
    writer: &mut crate::correctness::report::ReportWriter,
    case: &SeedCase,
    rows: &[crate::correctness::execute::CheckRow],
) {
    for row in rows {
        let path = case
            .force_path
            .as_ref()
            .map_or(case.path.as_str(), |(path, _)| path.as_str());

        writer
            .write_result(crate::correctness::report::ResultWrite {
                case_id: &case.case_id,
                check_id: &format!("{}-{path}-{}", case.case_id, row.kind.as_str()),
                kind: row.kind,
                status: row.status,
                reason: row.reason.as_deref(),
                comparison: row.comparison.as_ref(),
                paths: &row.paths,
                policy: case_value_policy(case),
                evidence: &row.evidence,
                accuracy: row.accuracy.as_ref(),
                certified: None,
            })
            .unwrap();
    }
}

#[test]
#[ignore = "requires explicit immutable candidate/reference cohort and a fresh evidence directory"]
fn lane_zero_real_workers_preserve_every_frozen_check() {
    use crate::correctness::report::{ReportProvenance, ReportWriter};
    use crate::worker::WorkerRole;

    let candidate_path = PathBuf::from(std::env::var("TS_FINAL_CANDIDATE").unwrap());
    let reference_path = PathBuf::from(std::env::var("TS_FINAL_REFERENCE").unwrap());
    let output = PathBuf::from(std::env::var("TS_FINAL_LANE_ZERO_OUTPUT").unwrap());
    let mut writer = ReportWriter::create(
        output.clone(),
        "final-lane-zero-exact".to_string(),
        ReportProvenance {
            profile_id: "dev-default-exact-fixtures".to_string(),
            candidate: candidate_path.clone(),
            reference: Some(reference_path.clone()),
            oracle_complete: true,
        },
    )
    .unwrap();

    let mut candidate = spawn(&candidate_path, WorkerRole::Candidate);
    let mut reference = Some(spawn(&reference_path, WorkerRole::Reference));
    crate::worker::reference_provenance::verify_loaded(reference.as_ref().unwrap(), &output)
        .unwrap();

    let cases = frozen_cases();
    assert_eq!(cases.len(), 8);
    let mut checks = 0;
    for case in cases {
        writer.write_case(&case).unwrap();
        let rows = run_case((&mut candidate, &mut reference), &case, (true, None)).unwrap();
        assert_eq!(rows.len(), case.checks.len(), "{}", case.case_id);
        for kind in &case.checks {
            let row = rows.iter().find(|row| row.kind == *kind).unwrap();
            assert_eq!(
                row.status,
                CheckStatus::Pass,
                "{} {kind:?}: {:?}",
                case.case_id,
                row.reason
            );
        }
        checks += rows.len();
        write_rows(&mut writer, &case, &rows);
    }

    assert_eq!(checks, 38);

    // Preserve exact-case component evidence; it has no whole-CLI manifest or verdict.
    drop(writer);
    std::fs::OpenOptions::new()
        .write(true)
        .open(output.join("report.incomplete.jsonl"))
        .unwrap()
        .sync_all()
        .unwrap();
    std::fs::write(
        output.join("gate-counts.txt"),
        format!("cases=8 checks={checks} failures=0\n"),
    )
    .unwrap();
}

fn run_exact_packet(mut cases: Vec<SeedCase>, expected_count: usize, destination: &str) {
    use std::collections::HashSet;

    use crate::correctness::report::{ReportProvenance, ReportWriter};
    use crate::worker::WorkerRole;

    assert_eq!(cases.len(), expected_count);

    let skipped: Vec<_> = std::env::var("TS_FINAL_PACKET_SKIP_CASES")
        .map(|value| value.split(',').map(str::to_string).collect())
        .unwrap_or_default();
    assert_eq!(skipped.iter().collect::<HashSet<_>>().len(), skipped.len());

    for id in &skipped {
        assert!(
            cases.iter().any(|case| &case.case_id == id),
            "unknown skipped case {id}"
        );
    }

    cases.retain(|case| !skipped.contains(&case.case_id));
    let selected_count = cases.len();
    assert_ne!(selected_count, 0);

    let candidate_path = PathBuf::from(std::env::var("TS_FINAL_CANDIDATE").unwrap());
    let reference_path = PathBuf::from(std::env::var("TS_FINAL_REFERENCE").unwrap());
    let output = PathBuf::from(std::env::var(destination).unwrap());

    let mut writer = ReportWriter::create(
        output.clone(),
        "final-exact-packet".to_string(),
        ReportProvenance {
            profile_id: "dev-default-exact-fixtures".to_string(),
            candidate: candidate_path.clone(),
            reference: Some(reference_path.clone()),
            oracle_complete: true,
        },
    )
    .unwrap();

    let mut candidate = spawn(&candidate_path, WorkerRole::Candidate);
    let mut reference = Some(spawn(&reference_path, WorkerRole::Reference));
    crate::worker::reference_provenance::verify_loaded(reference.as_ref().unwrap(), &output)
        .unwrap();

    let mut checks = 0;
    for case in cases {
        writer.write_case(&case).unwrap();
        let rows = run_case((&mut candidate, &mut reference), &case, (true, None)).unwrap();
        write_rows(&mut writer, &case, &rows);

        let kinds: HashSet<_> = rows.iter().map(|row| row.kind).collect();
        assert_eq!(
            kinds.len(),
            rows.len(),
            "{} duplicate check kind",
            case.case_id
        );

        for kind in &case.checks {
            assert!(
                kinds.contains(kind),
                "{} missing declared {kind:?}",
                case.case_id
            );
        }

        for row in &rows {
            assert_eq!(
                row.status,
                CheckStatus::Pass,
                "{} {:?}: {:?}",
                case.case_id,
                row.kind,
                row.reason
            );
        }

        checks += rows.len();
    }

    drop(writer);
    std::fs::OpenOptions::new()
        .write(true)
        .open(output.join("report.incomplete.jsonl"))
        .unwrap()
        .sync_all()
        .unwrap();
    std::fs::write(
        output.join("gate-counts.txt"),
        format!("cases={selected_count} checks={checks} failures=0 packet_cases={expected_count} reused_cases={}\n", skipped.len()),
    )
    .unwrap();
}

#[test]
#[ignore = "requires explicit immutable candidate/reference cohort and a fresh evidence directory"]
fn view_dispatch_real_workers_preserve_every_frozen_check() {
    let cases = ["select", "index", "unfold"]
        .into_iter()
        .flat_map(|family| seed_cases_for(family, true).unwrap())
        .filter(|case| case.force_path.is_some() && !case.gap)
        .collect();

    run_exact_packet(cases, 26, "TS_FINAL_VIEW_DISPATCH_OUTPUT");
}

#[test]
#[ignore = "requires explicit immutable candidate/reference cohort and a fresh evidence directory"]
fn all_nan_extrema_real_workers_preserve_every_frozen_check() {
    let cases = ["min", "max"]
        .into_iter()
        .flat_map(|family| seed_cases_for(family, true).unwrap())
        .filter(|case| {
            case.scenario == "all_nan_seed"
                && !case.gap
                && case
                    .force_path
                    .as_ref()
                    .is_none_or(|(name, version)| name == &case.path && version == "1.0.0")
        })
        .collect();

    run_exact_packet(cases, 4, "TS_FINAL_ALL_NAN_OUTPUT");
}
