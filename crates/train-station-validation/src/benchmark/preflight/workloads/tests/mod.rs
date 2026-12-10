use super::*;

#[test]
fn catalog_reads_export_manifests_without_role_or_fixture_artifacts() {
    let directory =
        std::env::temp_dir().join(format!("b3-workload-metadata-only-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(directory.join("summary.tsv"), "format\tb3-workload-export-v1\ndefault_rows\t89\nselected_rows\t2\nselected_kinds\t1\nnative_worker\t/missing-native\nnative_worker_sha256\tunused\n").unwrap();
    let mut manifest = format!("{HEADER}\n");
    for row in ["mlp_relu", "mlp_gelu"] {
        for workers in [1, 4] {
            manifest.push_str(&format!("workload-compositions\t{row}\tMlp\t101\t{workers}\tmissing.bin\tunused\tmissing-f32.bin\tunused\tmissing-f64.bin\tunused\n"));
        }
    }
    std::fs::write(directory.join("requests.tsv"), manifest).unwrap();
    std::fs::write(directory.join("package-d-summary.tsv"), "format\tb3-package-d-export-v1\nfrozen_rows\t19\nselected_rows\t1\nrequests\t1\nmemory_lifecycle\twarmup8;calls128;baseline-rss;repeat40;growth-cap8388608\n").unwrap();
    std::fs::write(directory.join("package-d-requests.tsv"), concat!(
        "definition_id\trow\tkind\tseed\tworkers\tscope\treset\tlifecycle\tframe\tsha256\treference_f32\treference_f32_sha256\treference_f64_shadow\treference_f64_shadow_sha256\n",
        "workload-package-D\tmlp_gelu\tMlp\t101\t1\tupdate\tclear\tforward-cold\tmissing.bin\tunused\tmissing-f32.bin\tunused\tmissing-f64.bin\tunused\n",
    )).unwrap();

    let mut census = Census::catalog();
    catalog(&directory, &mut census).unwrap();
    assert_eq!(census.rows.len(), 17);
    assert!(
        census
            .rows
            .values()
            .any(|row| row.force == "arm-step-stages")
    );
    assert!(census.rows.contains_key(&(
        "workload-package-D-mlp_gelu-update-clear-forward-cold-seed101-w1".into(),
        "forward_cold".into(),
        1,
    )));
    assert_eq!(census.unresolved.len(), 2);
    assert!(summary(&directory).is_err());
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn source_manifest_accepts_workspace_paths_and_rejects_changed_hashes_or_escape() {
    let directory = std::env::temp_dir().join(format!(
        "b3-workload-source-manifest-{}",
        std::process::id()
    ));
    std::fs::create_dir(&directory).unwrap();
    let root = crate::support_ledger::workspace_root();
    let mut manifest = "source\tsha256\n".to_string();
    for source in [
        "crates/train-station-validation/tests/ml_workloads/export.rs",
        "crates/train-station-validation/tests/ml_workloads/data.rs",
        "crates/train-station-validation/tests/ml_workloads/rows/mod.rs",
    ] {
        manifest.push_str(&format!(
            "{source}\t{}\n",
            file_sha256(&root.join(source)).unwrap()
        ));
    }
    let path = directory.join("sources.tsv");
    std::fs::write(&path, &manifest).unwrap();
    sources(&directory).unwrap();
    let (prefix, _) = manifest.rsplit_once('\t').unwrap();
    std::fs::write(&path, format!("{prefix}\t{}\n", "0".repeat(64))).unwrap();
    assert!(sources(&directory).is_err());
    std::fs::write(
        &path,
        manifest.replace("/tests/", "/../train-station-validation/tests/"),
    )
    .unwrap();
    assert!(sources(&directory).is_err());
    std::fs::remove_dir_all(directory).unwrap();
}
