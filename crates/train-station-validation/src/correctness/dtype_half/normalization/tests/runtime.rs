//! Exact public half normalization VJPs and their affected independent-row neighbors.

use std::path::PathBuf;

use crate::correctness::{CheckStatus, execute, seed_cases_for};
use crate::worker::{
    BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings, file_sha256,
};

mod raw_probe;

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

fn half_cases(family: &str) -> Vec<crate::correctness::SeedCase> {
    let cases: Vec<_> = seed_cases_for(family, true)
        .unwrap()
        .into_iter()
        .filter(|case| {
            case.scenario.starts_with("half_")
                && !super::super::mixed::is_mixed(&case.scenario)
                && !case.gap
                && (case.derivative_order == 1
                    || (family == "layer_norm" && case.scenario == "half_bf16_large_constant"))
        })
        .collect();

    let base = if family == "rms_norm" { 30 } else { 31 };
    let paths =
        crate::correctness::cases_catalog::registered_kernel_paths(&format!("{family}_f64"))
            .unwrap();
    let available = paths
        .iter()
        .filter(|path| crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()))
        .count();

    assert_eq!(cases.len(), base * (1 + available));
    assert_eq!(
        cases.iter().map(|case| case.checks.len()).sum::<usize>(),
        base * (4 + 5 * available)
    );

    cases
}

#[test]
fn half_normalization_catalog_keeps_every_typed_vector_identity() {
    for family in ["layer_norm", "rms_norm"] {
        let cases = half_cases(family);
        let base = cases
            .iter()
            .filter(|case| case.force_path.is_none())
            .count();

        for path in
            crate::correctness::cases_catalog::registered_kernel_paths(&format!("{family}_f64"))
                .unwrap()
        {
            if !crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()) {
                continue;
            }

            let name = path.name;
            assert_eq!(
                cases
                    .iter()
                    .filter(|case| {
                        case.force_path
                            .as_ref()
                            .is_some_and(|(path, version)| path == &name && version == "1.0.0")
                    })
                    .count(),
                base
            );
        }
    }
}

fn run_half_cases(mut cases: Vec<crate::correctness::SeedCase>) {
    if let Ok(selection) = std::env::var("TS_FINAL_PACKET_CASES") {
        let selected: Vec<_> = selection.split(',').collect();
        let unique: std::collections::HashSet<_> = selected.iter().collect();
        assert_eq!(unique.len(), selected.len());
        for id in &selected {
            assert!(cases.iter().any(|case| case.case_id == *id));
        }
        cases.retain(|case| selected.contains(&case.case_id.as_str()));
        assert!(!cases.is_empty());
    }

    let expected_checks: usize = cases.iter().map(|case| case.checks.len()).sum();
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
                row.reason,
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

#[test]
#[ignore = "requires the assigned candidate/reference workers and packet artifact directory"]
fn rms_half_native_seeded_vjps_and_neighbors_keep_independent_checks() {
    run_half_cases(half_cases("rms_norm"));
}

#[test]
#[ignore = "requires the assigned candidate/reference workers and packet artifact directory"]
fn layer_half_native_seeded_vjps_and_conflicts_keep_independent_checks() {
    run_half_cases(half_cases("layer_norm"));
}

#[test]
#[ignore = "requires the assigned candidate/reference workers and packet artifact directory"]
fn mixed_affine_normalization_paired_workers() {
    let cases: Vec<_> = ["layer_norm", "rms_norm"]
        .into_iter()
        .flat_map(|family| seed_cases_for(family, true).unwrap())
        .filter(|case| !case.gap && super::super::mixed::is_mixed(&case.scenario))
        .collect();
    assert_eq!(
        cases
            .iter()
            .filter(|case| case.force_path.is_none())
            .count(),
        14
    );
    run_half_cases(cases);
}
