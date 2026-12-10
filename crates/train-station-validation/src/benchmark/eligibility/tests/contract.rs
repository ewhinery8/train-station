//! Contract identity stays with its operation; run identity covers shared provenance.

use super::super::{Gate, judge, load};
use crate::benchmark::eligibility::tests::{fixture_root, write_passing_fixture};
use crate::worker::RecipeId;

#[test]
fn mixed_contract_versions_veto_their_operation_without_changing_run_identity() {
    for (operation, version) in [
        ("fill", "typed-1.0.0"),
        ("arange", "typed-1.0.0"),
        ("fill", "9.9.9"),
        ("arange", "9.9.9"),
    ] {
        let root = fixture_root(&format!("mixed-contract-{operation}"));
        write_passing_fixture(&root);
        let path = root.join("report.jsonl");
        let original = std::fs::read_to_string(&path).unwrap();
        let sibling = original
            .lines()
            .filter(|line| line.contains("case_definition") || line.contains("validation_result"))
            .map(|line| {
                let line = line
                    .replace("add-a", "sibling-a")
                    .replace("add-b", "sibling-b")
                    .replace(
                        r#""operation":"add""#,
                        &format!(r#""operation":"{operation}""#),
                    );
                if line.contains("sibling-b") {
                    line.replace(
                        r#""semantic_version":"1.0.0""#,
                        &format!(r#""semantic_version":"{version}""#),
                    )
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, format!("{original}{sibling}\n")).unwrap();
        let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
        let verdict = judge(Gate {
            identity_match: run.identity_match,
            checksum_match: run.checksum_match,
            required_results: run.has_summary && run.hit("add").has_result,
            oracle_verdict: run.hit("add").class_oracle("contiguous-same"),
            ..Gate::clear()
        });
        assert!(
            verdict.speed_eligible && verdict.oracle_eligible,
            "{operation}: {verdict:?}"
        );
        assert!(!run.hit(operation).class_oracle("contiguous-same"));
        assert!(
            !judge(Gate {
                identity_match: run.identity_match,
                oracle_verdict: run.hit(operation).class_oracle("contiguous-same"),
                ..Gate::clear()
            })
            .speed_eligible
        );
        assert!(RecipeId::from_contract(operation, "1.0.0").is_some());
        assert!(RecipeId::from_contract(operation, "typed-1.0.0").is_some());
        assert!(RecipeId::from_contract(operation, "9.9.9").is_none());
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn declared_gradient_evidence_supports_but_cannot_establish_forward_accuracy() {
    let root = fixture_root("gradient-support");
    write_passing_fixture(&root);
    let path = root.join("report.jsonl");
    let original = std::fs::read_to_string(&path).unwrap();
    let supporting = original
        .lines()
        .map(|line| {
            if !line.contains(r#""case_id":"add-b""#) {
                return line.to_string();
            }
            line.replace(
                r#""inputs":"#,
                r#""required_checks":["gradient_oracle","canonical_invariance"],"inputs":"#,
            )
            .replace(
                r#""check_kind":"accuracy_oracle""#,
                r#""check_kind":"gradient_oracle""#,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, &supporting).unwrap();
    let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    assert!(run.hit("add").class_oracle("contiguous-same"));
    assert!(run.configuration_match(
        ("add", "contiguous-same"),
        &["add_cpu_avx512@1.0.0+serial@1".to_string()]
    ));
    for mutant in [
        supporting
            .lines()
            .filter(|line| !line.contains(r#""check_kind":"gradient_oracle""#))
            .collect::<Vec<_>>()
            .join("\n"),
        supporting.replace(
            r#""check_kind":"gradient_oracle","status":"pass""#,
            r#""check_kind":"gradient_oracle","status":"fail""#,
        ),
        supporting.replace(
            r#""check_kind":"gradient_oracle","status":"pass""#,
            r#""check_kind":"gradient_oracle","status":"inconclusive""#,
        ),
        supporting.replace(
            r#""required_checks":["gradient_oracle","canonical_invariance"]"#,
            r#""required_checks":["accuracy_oracle","gradient_oracle","canonical_invariance"]"#,
        ),
        supporting
            .lines()
            .filter(|line| !line.contains(r#""case_id":"add-a""#))
            .collect::<Vec<_>>()
            .join("\n"),
    ] {
        std::fs::write(&path, mutant).unwrap();
        assert!(
            !load(&root, "release-cpu", &root.join("candidate"))
                .unwrap()
                .hit("add")
                .class_oracle("contiguous-same")
        );
    }
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn unavailable_forced_oracles_neither_veto_available_accuracy_nor_validate_their_path() {
    let root = fixture_root("unavailable-oracle");
    write_passing_fixture(&root);
    let path = root.join("report.jsonl");
    let original = std::fs::read_to_string(&path).unwrap();
    let deferred = original
        .lines()
        .map(|line| {
            if line.contains(r#""case_id":"add-b""#) {
                line.replacen(
                    r#""status":"pass""#,
                    r#""status":"inconclusive","reason":"hardware-deferred""#,
                    1,
                )
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, &deferred).unwrap();
    assert!(
        !load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .hit("add")
            .class_oracle("contiguous-same")
    );
    std::fs::write(root.join("environment.txt"), "avx512f=false\n").unwrap();
    let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    assert!(run.hit("add").class_oracle("contiguous-same"));
    assert!(run.configuration_match(
        ("add", "contiguous-same"),
        &["add_cpu_scalar@1.0.0+serial@1".to_string()]
    ));
    assert!(!run.configuration_match(
        ("add", "contiguous-same"),
        &["add_cpu_avx512@1.0.0+serial@1".to_string()]
    ));
    for mutant in [
        deferred
            .lines()
            .filter(|line| !line.contains(r#""case_id":"add-a""#))
            .collect::<Vec<_>>()
            .join("\n"),
        deferred.replace(
            r#""status":"inconclusive","reason":"hardware-deferred""#,
            r#""status":"fail","reason":"hardware-deferred""#,
        ),
    ] {
        std::fs::write(&path, mutant).unwrap();
        let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
        assert!(!run.hit("add").class_oracle("contiguous-same"));
        assert!(!run.configuration_match(
            ("add", "contiguous-same"),
            &["add_cpu_avx512@1.0.0+serial@1".to_string()]
        ));
    }
    let _ = std::fs::remove_dir_all(root);
}

#[test]
#[ignore = "manual replay of saved release-run classification fields and timed frames"]
fn saved_release_convolution_classification_accepts_only_available_paths() {
    use crate::worker::{ProtocolLimits, WorkerOutcome, decode_frame};

    let root = std::path::PathBuf::from(std::env::var("TS_Q5E_CLASSIFICATION_RUN").unwrap());
    let frames = std::path::PathBuf::from(std::env::var("TS_Q5E_TIMED_FRAMES").unwrap());
    let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    let hit = run.hit("conv2d");
    assert!(run.has_summary && run.identity_match && run.checksum_match);
    assert!(hit.class_oracle("contiguous-mixed"));
    assert!(!run.configuration_match(
        ("conv2d", "contiguous-mixed"),
        &["conv2d_cpu_avx512@1.0.0+conv-serial-wide-k64@1".to_string()],
    ));
    for repeat in 0..2 {
        for block in 0..2 {
            let read = |role| {
                let path = frames.join(format!(
                    "repeats/{repeat}/{role}-process0/outcome-{block}.bin"
                ));
                let bytes = std::fs::read(path).unwrap();
                WorkerOutcome::decode(decode_frame(&bytes).unwrap().1, ProtocolLimits::DEFAULT)
                    .unwrap()
                    .1
            };
            let WorkerOutcome::Timed { facts, paths, .. } = read("candidate") else {
                panic!("expected candidate Timed frame");
            };
            let WorkerOutcome::Timed {
                facts: reference, ..
            } = read("libtorch")
            else {
                panic!("expected native Timed frame");
            };
            let paths: Vec<_> = paths.iter().map(|path| path.identifier()).collect();
            let verdict = judge(Gate {
                skipped: facts.work_skipped(),
                reused_ready: facts.reused_ready(),
                fence_omitted: !facts.fence_observed(),
                materialized_inside: facts.materialized_inside(),
                recipe_known: RecipeId::from_contract(&hit.name, &hit.version).is_some(),
                required_results: run.has_summary && hit.has_result,
                checksum_match: run.checksum_match,
                identity_match: run.identity_match,
                configuration_match: run
                    .configuration_match(("conv2d", "contiguous-mixed"), &paths),
                debug_as_release: facts.debug_build(),
                oracle_verdict: hit.class_oracle("contiguous-mixed"),
                budget_match: facts.worker_budget() == reference.worker_budget(),
                ..Gate::clear()
            });
            assert!(
                verdict.speed_eligible && verdict.oracle_eligible,
                "{repeat}/{block}: {paths:?} {verdict:?}"
            );
        }
    }
}
