//! Half class losses retain their native, accuracy, state and invariance gates.

use std::path::PathBuf;

use crate::correctness::{CheckStatus, execute, seed_cases_for};
use crate::worker::{
    BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings, file_sha256,
};

fn worker(role: WorkerRole) -> IsolatedWorker {
    let variable = if role == WorkerRole::Candidate {
        "TRAIN_STATION_CANDIDATE"
    } else {
        "TRAIN_STATION_REFERENCE"
    };
    let path = PathBuf::from(std::env::var_os(variable).expect("assigned worker binary"));
    let configuration =
        WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap();
    let mut worker = IsolatedWorker::spawn(&path, configuration).unwrap();
    worker.handshake(role).unwrap();
    worker
}

fn half_cases() -> (Vec<crate::correctness::SeedCase>, usize) {
    let cases: Vec<_> = seed_cases_for("cross_entropy", true)
        .unwrap()
        .into_iter()
        .filter(|case| case.scenario.starts_with("half_") && !case.gap)
        .collect();

    // Twelve original fixtures and 36 shape fixtures, two dtypes and both derivative orders.
    let boundary = 2 * 2;
    let baseline = (12 + 36) * 2 * 2 + boundary;
    let available = crate::correctness::cases_catalog::registered_kernel_paths("cross_entropy")
        .unwrap()
        .iter()
        .filter(|path| crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()))
        .count();

    assert_eq!(
        cases
            .iter()
            .filter(|case| case.force_path.is_none())
            .count(),
        baseline
    );
    assert_eq!(cases.len(), baseline * (1 + available));
    let checks = baseline * (4 + 5 * available);
    assert_eq!(
        cases.iter().map(|case| case.checks.len()).sum::<usize>(),
        checks
    );

    (cases, checks)
}

#[test]
fn half_class_loss_catalog_keeps_index_and_probability_shape_populations() {
    let (cases, _) = half_cases();
    let baseline: Vec<_> = cases
        .iter()
        .filter(|case| case.force_path.is_none())
        .collect();

    for prefix in ["_shape_index_", "_form_probability_weight_"] {
        assert_eq!(
            baseline
                .iter()
                .filter(|case| case.scenario.contains(prefix)
                    && !case.scenario.contains("_mean_three_rows_"))
                .count(),
            18 * 2 * 2
        );
    }

    assert_eq!(
        baseline
            .iter()
            .filter(|case| case.scenario.contains("_mean_three_rows_"))
            .count(),
        2 * 2
    );

    for case in baseline {
        let probability = case.scenario.contains("_form_probability_weight_");
        assert_eq!(
            case.fixture.tensors().len(),
            if probability { 3 } else { 2 }
        );
        for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
            assert_eq!(tensor.leaf_id().is_some(), slot == 0 || probability);
        }
    }
}

#[test]
#[ignore = "requires assigned workers and a packet artifact directory"]
fn half_class_index_native_and_independent_checks_cover_affected_cells_and_neighbors() {
    let (cases, expected_checks) = half_cases();
    let root = PathBuf::from(
        std::env::var_os("TS_FINAL_PACKET_RUNTIME_DIR").expect("packet artifact directory"),
    );
    std::fs::create_dir_all(&root).unwrap();

    let mut candidate = worker(WorkerRole::Candidate);
    let mut reference = Some(worker(WorkerRole::Reference));
    let mut manifest = String::new();
    let mut failures = Vec::new();
    let mut checked = 0;

    for case in &cases {
        let directory = root.join(&case.case_id);
        std::fs::create_dir_all(&directory).unwrap();
        let fixture = directory.join("fixture.bin");
        std::fs::write(&fixture, case.fixture.encode().unwrap()).unwrap();
        std::fs::write(directory.join("attributes.bin"), &case.attributes).unwrap();

        if let Some(seed) = &case.seed {
            std::fs::write(
                directory.join("seed.bin"),
                seed.iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }

        let rows = execute::run_case((&mut candidate, &mut reference), case, (true, None)).unwrap();
        assert_eq!(rows.len(), case.checks.len());
        for row in rows {
            manifest.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{:?}\n",
                case.case_id,
                row.kind.as_str(),
                row.status.as_str(),
                file_sha256(&fixture).unwrap(),
                case.obligation_ids.join(";"),
                row.reason
            ));

            std::fs::write(
                directory.join(format!("{}.txt", row.kind.as_str())),
                &row.evidence,
            )
            .unwrap();

            if row.status != CheckStatus::Pass {
                failures.push(format!("{} {:?}: {:?}", case.case_id, row.kind, row.reason));
            }
            checked += 1;
        }
    }

    std::fs::write(root.join("checks.tsv"), manifest).unwrap();

    candidate.shutdown().unwrap();
    reference.as_mut().unwrap().shutdown().unwrap();

    assert_eq!(checked, expected_checks);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
