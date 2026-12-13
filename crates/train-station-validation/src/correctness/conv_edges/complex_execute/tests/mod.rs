use crate::correctness::{CheckKind, CheckStatus, seed_cases_for};
use crate::worker::{BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings};

#[test]
fn forced_complex_rms_rows_execute_vector_schedules_and_seeded_invariance() {
    let mut path = std::env::current_exe().unwrap();
    path.pop();
    path.pop();
    path.push("train-station-candidate");

    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&path, configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    let mut executed = 0;
    for case in seed_cases_for("rms_norm", true)
        .unwrap()
        .iter()
        .filter(|case| {
            !case.gap
                && case.scenario.ends_with("_rms_tail")
                && case.force_path.as_ref().is_some_and(|(name, _)| {
                    name == "rms_norm_complex_cpu_sse" || name == "rms_norm_complex_cpu_avx2"
                })
        })
    {
        let rows = super::execute((&mut worker, None), case, false).unwrap();
        assert!(
            rows.iter().all(|row| row.status != CheckStatus::Fail),
            "{}",
            case.case_id
        );
        for kind in [CheckKind::Dispatch, CheckKind::CanonicalInvariance] {
            assert!(
                rows.iter()
                    .any(|row| row.kind == kind && row.status == CheckStatus::Pass)
            );
        }
        executed += 1;
    }

    worker.shutdown().unwrap();
    assert!(executed > 0);
}
