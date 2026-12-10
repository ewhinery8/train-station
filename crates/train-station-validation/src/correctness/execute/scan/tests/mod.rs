//! Real-wire regressions for half scalar and nonuniform scan cotangents.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::correctness::{CheckStatus, seed_cases_for};
use crate::worker::{BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings};

fn spawn(path: &Path, role: WorkerRole) -> IsolatedWorker {
    let settings = WorkerSettings::DEFAULT.with_timeout_milliseconds(120_000);
    let mut worker = IsolatedWorker::spawn(
        path,
        WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap(),
    )
    .unwrap();
    worker.handshake(role).unwrap();
    worker
}

fn capture_reference(worker: &IsolatedWorker, output: &Path) {
    let source = PathBuf::from(std::env::var("TS_FINAL_REFERENCE_EVIDENCE").unwrap());
    std::fs::create_dir(output.join("engines")).unwrap();

    for name in ["shim", "libtorch-cpu", "libtorch-core", "libtorch-c10"] {
        std::fs::copy(
            source.join(format!("engines/{name}.txt")),
            output.join(format!("engines/{name}.txt")),
        )
        .unwrap();
    }

    crate::worker::reference_provenance::verify_loaded(worker, output).unwrap();
    std::fs::write(
        output.join("reference-loaded-maps.txt"),
        worker.loader_maps().unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "requires immutable candidate/reference workers and a fresh native evidence directory"]
fn half_scan_real_seed_wire_preserves_scalar_and_nonuniform_vjps() {
    let candidate_path = PathBuf::from(std::env::var("TS_FINAL_CANDIDATE").unwrap());
    let reference_path = PathBuf::from(std::env::var("TS_FINAL_REFERENCE").unwrap());
    let output = PathBuf::from(std::env::var("TS_FINAL_SCAN_SEED_OUTPUT").unwrap());

    std::fs::create_dir(&output).unwrap();
    let mut candidate = spawn(&candidate_path, WorkerRole::Candidate);
    let mut reference = Some(spawn(&reference_path, WorkerRole::Reference));
    capture_reference(reference.as_ref().unwrap(), &output);

    let mut evidence = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("case-checks.tsv"))
        .unwrap();

    let mut cases = 0;
    let mut checks = 0;
    for family in ["cumsum_f16", "cumsum_bf16", "cumprod_f16", "cumprod_bf16"] {
        let public = seed_cases_for(family, false).unwrap();
        for scenario in ["scalar", "seeded_rows"] {
            let case = public
                .iter()
                .find(|case| case.scenario == scenario && case.derivative_order == 1)
                .unwrap();
            let rows = crate::correctness::execute::run_case(
                (&mut candidate, &mut reference),
                case,
                (true, None),
            )
            .unwrap();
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
                writeln!(
                    evidence,
                    "{}\t{}\t{:?}",
                    case.case_id,
                    kind.as_str(),
                    row.status
                )
                .unwrap();
            }

            checks += rows.len();
            cases += 1;
        }
    }

    assert_eq!((cases, checks), (8, 32));
    evidence.sync_all().unwrap();

    std::fs::write(
        output.join("gate-counts.txt"),
        format!("cases={cases} checks={checks} failures=0\n"),
    )
    .unwrap();
}
