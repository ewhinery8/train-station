//! Tests for the benchmark eligibility gate: evidence admission, vetoes and rejection paths.

pub(super) mod contract;

use std::path::PathBuf;

use super::{Gate, judge, load, speedup_ratio};
use crate::worker::RecipeId;

#[test]
fn expected_error_invariance_neither_establishes_nor_vetoes_numeric_accuracy() {
    let root = fixture_root("error-invariance");
    write_passing_fixture(&root);
    let path = root.join("report.jsonl");
    let original = std::fs::read_to_string(&path).unwrap();

    let error_case = original
        .lines()
        .map(|line| {
            if !line.contains(r#""case_id":"add-b""#) {
                return line.to_string();
            }
            line.replace(
                r#""inputs":"#,
                r#""required_checks":["expected_error","canonical_invariance"],"inputs":"#,
            )
            .replace(
                r#""check_kind":"accuracy_oracle""#,
                r#""check_kind":"expected_error""#,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, &error_case).unwrap();

    assert!(
        load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .hit("add")
            .oracle()
    );

    let only_errors = error_case
        .lines()
        .filter(|line| !line.contains(r#""case_id":"add-a""#))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, only_errors).unwrap();

    assert!(
        !load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .hit("add")
            .oracle()
    );

    for status in ["fail", "inconclusive"] {
        std::fs::write(
            &path,
            error_case.replace(
                r#""check_kind":"expected_error","status":"pass""#,
                &format!(r#""check_kind":"expected_error","status":"{status}""#),
            ),
        )
        .unwrap();
        assert!(
            !load(&root, "release-cpu", &root.join("candidate"))
                .unwrap()
                .hit("add")
                .oracle()
        );
    }

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn invariance_admission_honors_declared_obligations_and_rejects_bad_evidence() {
    let root = fixture_root("declared-checks");
    write_passing_fixture(&root);
    let path = root.join("report.jsonl");

    let declared = std::fs::read_to_string(&path).unwrap().replace(
        r#""inputs":"#,
        r#""required_checks":["accuracy_oracle"],"inputs":"#,
    );

    let accuracy_only = declared
        .lines()
        .filter(|line| !line.contains(r#""check_kind":"canonical_invariance""#))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, &accuracy_only).unwrap();

    assert!(
        load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .hit("add")
            .oracle()
    );

    std::fs::write(
        &path,
        accuracy_only.replace(
            r#""required_checks":["accuracy_oracle"]"#,
            r#""required_checks":["accuracy_oracle","canonical_invariance"]"#,
        ),
    )
    .unwrap();

    assert!(
        !load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .hit("add")
            .oracle()
    );

    for status in ["fail", "inconclusive"] {
        std::fs::write(
            &path,
            declared.replace(
                r#""check_kind":"canonical_invariance","status":"pass""#,
                &format!(r#""check_kind":"canonical_invariance","status":"{status}""#),
            ),
        )
        .unwrap();
        assert!(
            !load(&root, "release-cpu", &root.join("candidate"))
                .unwrap()
                .hit("add")
                .oracle()
        );
    }

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn mutants_and_reject_paths_fail_eligibility() {
    for (fault, reason) in [
        ("skip", "deliberately skipped work"),
        ("reuse", "reused ready output"),
        ("fence", "omitted completion fence"),
        ("materialize", "materialized inputs inside the timer"),
        ("recipe", "stale or unknown recipe"),
        ("result", "missing required result"),
        ("checksum", "artifact checksum mismatch"),
        (
            "identity",
            "mismatched artifact profile or configuration identity",
        ),
        ("debug", "debug build presented as release measurement"),
    ] {
        let verdict = judge(fault_gate(fault));
        assert!(
            !verdict.speed_eligible && verdict.speed_reason == reason,
            "{fault}"
        );

        if matches!(
            fault,
            "skip" | "reuse" | "fence" | "materialize" | "result" | "checksum" | "identity"
        ) {
            assert!(!verdict.oracle_eligible, "{fault}");
        }
    }

    assert!(
        !judge(Gate {
            oracle_verdict: false,
            ..Gate::clear()
        })
        .oracle_eligible
    );
    assert!(judge(Gate::clear()).speed_eligible);
    assert!(speedup_ratio(20.0, 10.0).is_some_and(|ratio| (ratio - 2.0).abs() < 1e-9));
    assert!(RecipeId::from_contract("add", "9.9.9").is_none());

    let root = fixture_root("mutants");
    write_passing_fixture(&root);

    assert!(
        load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .hit("add")
            .oracle()
    );

    mutate_and_reject(&root, "failed_metrics", |report| {
        *report = report.replacen(
            r#""check_kind":"accuracy_oracle","status":"pass""#,
            r#""check_kind":"accuracy_oracle","status":"fail""#,
            1,
        );
    });
    mutate_and_reject(&root, "inconclusive_metrics", |report| {
        *report = report.replacen(
            r#""check_kind":"accuracy_oracle","status":"pass""#,
            r#""check_kind":"accuracy_oracle","status":"inconclusive""#,
            1,
        );
    });
    mutate_and_reject(&root, "incomplete_summary", |report| {
        *report = report.replace(r#""completion":"complete""#, r#""completion":"incomplete""#);
    });
    mutate_and_reject(&root, "missing_sibling", |report| {
        *report = report
            .lines()
            .filter(|line| {
                !(line.contains(r#""case_id":"add-b""#) && line.contains("validation_result"))
            })
            .collect::<Vec<_>>()
            .join("\n");
    });
    mutate_and_reject(&root, "mixed_versions", |report| {
        *report = report.replace(
            r#""case_id":"add-b","operation":"add","semantic_version":"1.0.0""#,
            r#""case_id":"add-b","operation":"add","semantic_version":"9.9.9""#,
        );
    });
    mutate_and_reject(&root, "stale_identity", |report| {
        *report = report.replace(
            r#""profile_id":"release-cpu""#,
            r#""profile_id":"debug-cpu""#,
        );
    });
    mutate_and_reject(&root, "skipped_without_hardware_deferral", |report| {
        *report = report.replacen(
            r#""check_kind":"canonical_invariance","status":"pass""#,
            r#""check_kind":"canonical_invariance","status":"skipped""#,
            1,
        );
    });

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn timed_paths_must_match_a_validated_class_and_configuration() {
    let root = fixture_root("configuration");
    write_passing_fixture(&root);
    let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    let same = ("add", "contiguous-same");
    let scalar = "add_cpu_scalar@1.0.0+serial@4".to_string();

    assert!(run.configuration_match(same, std::slice::from_ref(&scalar)));

    for (case, paths) in [
        (same, vec![]),
        (same, vec!["add_cpu_avx2@1.0.0+serial@1".to_string()]),
        (
            same,
            vec![scalar.clone(), "add_cpu_scalar@1.0.0+pool@1".to_string()],
        ),
        (("add", "contiguous-mixed"), vec![scalar.clone()]),
        (("sub", "contiguous-same"), vec![scalar.clone()]),
    ] {
        let verdict = judge(Gate {
            configuration_match: run.configuration_match(case, &paths),
            ..Gate::clear()
        });
        assert!(
            !verdict.oracle_eligible && !verdict.speed_eligible,
            "{case:?} {paths:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn hardware_deferral_is_structured_not_free_text() {
    let root = fixture_root("deferral");
    let skip_avx512 = |report: &mut String| {
        *report = report.replacen(
            r#""case_id":"add-b","check_kind":"canonical_invariance","status":"pass""#,
            r#""case_id":"add-b","check_kind":"canonical_invariance","status":"skipped","reason":"hardware-deferred""#,
            1,
        );
    };

    mutate_and_reject(&root, "free_text_deferral", skip_avx512);
    std::fs::write(
        root.join("environment.txt"),
        "avx2=true\nfma=true\navx512f=false\n",
    )
    .unwrap();

    let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    assert!(run.hit("add").oracle());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn checksum_mismatch_is_detected_on_a_validated_run() {
    let root = fixture_root("checksum");
    write_passing_fixture(&root);
    let candidate = root.join("candidate");
    let matched = load(&root, "release-cpu", &candidate).unwrap();
    assert!(matched.checksum_match && matched.hit("add").oracle());

    assert!(
        judge(Gate {
            checksum_match: true,
            identity_match: matched.identity_match,
            oracle_verdict: true,
            required_results: true,
            ..Gate::clear()
        })
        .oracle_eligible
    );

    std::fs::write(root.join("blob.bin"), b"tampered").unwrap();
    let broken = load(&root, "release-cpu", &candidate).unwrap();
    let verdict = judge(Gate {
        checksum_match: broken.checksum_match,
        ..Gate::clear()
    });

    assert!(!broken.checksum_match && !verdict.oracle_eligible && !verdict.speed_eligible);
    assert_eq!(verdict.oracle_reason, "artifact checksum mismatch");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn native_reference_requires_its_own_validated_artifact() {
    let root = fixture_root("reference-identity");
    write_passing_fixture(&root);
    let reference = root.join("reference");
    std::fs::write(&reference, b"native worker").unwrap();
    assert!(!super::reference_sha_matches(&root, &reference));
    let expected = crate::worker::file_sha256(&reference).unwrap();
    std::fs::write(
        root.join("engines/reference.txt"),
        format!("sha256={expected}\n"),
    )
    .unwrap();
    assert!(super::reference_sha_matches(&root, &reference));
    assert!(!super::reference_sha_matches(
        &root,
        &root.join("candidate")
    ));
    std::fs::write(&reference, b"substituted worker").unwrap();
    assert!(!super::reference_sha_matches(&root, &reference));
    std::fs::remove_dir_all(&root).unwrap();
}

fn mutate_and_reject(root: &PathBuf, label: &str, mutate: impl FnOnce(&mut String)) {
    write_passing_fixture(root);
    let path = root.join("report.jsonl");
    let mut text = std::fs::read_to_string(&path).unwrap();
    mutate(&mut text);
    std::fs::write(&path, text).unwrap();

    let run = load(root, "release-cpu", &root.join("candidate")).unwrap();
    let hit = run.hit("add");
    let verdict = judge(Gate {
        recipe_known: RecipeId::from_contract(&hit.name, &hit.version).is_some(),
        required_results: hit.has_result && run.has_summary,
        checksum_match: run.checksum_match,
        identity_match: run.identity_match,
        oracle_verdict: hit.oracle(),
        ..Gate::clear()
    });

    assert!(
        !verdict.oracle_eligible && !verdict.speed_eligible,
        "{label}"
    );
}

pub(super) fn write_passing_fixture(root: &PathBuf) {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root.join("engines")).unwrap();
    std::fs::write(root.join("blob.bin"), b"intact").unwrap();
    let digest = crate::worker::file_sha256(&root.join("blob.bin")).unwrap();
    let candidate = root.join("candidate");
    std::fs::write(&candidate, b"bin").unwrap();
    let candidate_sha = crate::worker::file_sha256(&candidate).unwrap();

    std::fs::write(
        root.join("engines/candidate.txt"),
        format!("sha256={candidate_sha}\n"),
    )
    .unwrap();

    let inv = r#"{"status":"pass","canonical_kind":"canonical","configs_compared":1,"bitwise_mismatches":0,"hardware_deferred":0,"ineligible":0,"fusion_note":"fusion_not_shipped","reason":null}"#;
    let mut body = String::from(
        r#"{"kind":"run_manifest","run_id":"src","payload":{"profiles":[{"profile_id":"release-cpu","math_mode":"strict"}]}}
"#,
    );

    let tensor = |name: &str| {
        format!(
            r#"{{"name":"{name}","shape":[4],"dtype":"f32","byte_offset":0,"byte_strides":[4]}}"#
        )
    };

    for (case_id, kernel) in [("add-a", "add_cpu_scalar"), ("add-b", "add_cpu_avx512")] {
        body.push_str(&format!(
            r#"{{"kind":"case_definition","run_id":"src","payload":{{"case_id":"{case_id}","operation":"add","semantic_version":"1.0.0","inputs":[{},{}],"obligation_ids":["add/f32/cpu/0/{kernel}/contiguous/forward_values"]}}}}
"#,
            tensor("left"),
            tensor("right")
        ));
    }

    for (case_id, kernel) in [("add-a", "add_cpu_scalar"), ("add-b", "add_cpu_avx512")] {
        body.push_str(&format!(
                r#"{{"kind":"validation_result","run_id":"src","record_id":"r-{case_id}-acc","payload":{{"case_id":"{case_id}","check_kind":"accuracy_oracle","status":"pass","selected_paths":[{{"engine_id":"candidate","path_ids":["{kernel}@1.0.0+serial@1"]}},{{"engine_id":"libtorch","path_ids":[]}}],"max_ulp":0,"bound_ratio_max":null,"invariance":null,"sha256":"{digest}","path":"blob.bin"}}}}
{{"kind":"validation_result","run_id":"src","record_id":"r-{case_id}-inv","payload":{{"case_id":"{case_id}","check_kind":"canonical_invariance","status":"pass","max_ulp":null,"bound_ratio_max":null,"invariance":{inv}}}}}
"#
            ));
    }

    body.push_str(
            r#"{"kind":"run_summary","run_id":"src","payload":{"completion":"complete","status":"pass","case_id":"none"}}
"#,
        );

    std::fs::write(root.join("report.jsonl"), body).unwrap();
}

#[test]
fn inconclusive_vetoes_one_shape_class_and_fail_vetoes_the_operation() {
    let root = fixture_root("class-veto");
    write_class_fixture(&root, "inconclusive");
    let run = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    let hit = run.hit("add");
    assert!(!hit.oracle());
    assert!(hit.class_oracle("contiguous-same"));
    assert!(!hit.class_oracle("contiguous-mixed"));

    write_class_fixture(&root, "fail");
    let failed = load(&root, "release-cpu", &root.join("candidate")).unwrap();
    let hit = failed.hit("add");
    assert!(!hit.class_oracle("contiguous-same"));
    assert!(!hit.class_oracle("contiguous-mixed"));

    let _ = std::fs::remove_dir_all(&root);
}

fn write_class_fixture(root: &PathBuf, mixed_status: &str) {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root.join("engines")).unwrap();
    std::fs::write(root.join("blob.bin"), b"intact").unwrap();
    let digest = crate::worker::file_sha256(&root.join("blob.bin")).unwrap();
    let candidate = root.join("candidate");
    std::fs::write(&candidate, b"bin").unwrap();
    let candidate_sha = crate::worker::file_sha256(&candidate).unwrap();

    std::fs::write(
        root.join("engines/candidate.txt"),
        format!("sha256={candidate_sha}\n"),
    )
    .unwrap();

    let reason = if mixed_status == "fail" {
        "bound ratio exceeded"
    } else {
        "shared-leaf graph: independent-input gradient oracle does not apply"
    };

    let inv = r#"{"status":"pass","canonical_kind":"canonical","configs_compared":1,"bitwise_mismatches":0,"hardware_deferred":0,"ineligible":0,"fusion_note":"fusion_not_shipped","reason":null}"#;
    let mut body = String::from(
        r#"{"kind":"run_manifest","run_id":"src","payload":{"profiles":[{"profile_id":"release-cpu","math_mode":"strict"}]}}
"#,
    );

    body.push_str(
        r#"{"kind":"case_definition","run_id":"src","payload":{"case_id":"add-same","operation":"add","semantic_version":"1.0.0","inputs":[{"name":"l","shape":[4],"dtype":"f32","byte_offset":0,"byte_strides":[4]},{"name":"r","shape":[4],"dtype":"f32","byte_offset":0,"byte_strides":[4]}],"obligation_ids":["add/f32/cpu/0/add_cpu_scalar/contiguous/forward_values"]}}
{"kind":"case_definition","run_id":"src","payload":{"case_id":"add-mixed","operation":"add","semantic_version":"1.0.0","inputs":[{"name":"l","shape":[4],"dtype":"f32","byte_offset":0,"byte_strides":[4]},{"name":"r","shape":[8],"dtype":"f32","byte_offset":0,"byte_strides":[4]}],"obligation_ids":["add/f32/cpu/0/add_cpu_scalar/broadcast/forward_values"]}}
"#,
    );

    for case_id in ["add-same", "add-mixed"] {
        body.push_str(&format!(
            r#"{{"kind":"validation_result","run_id":"src","record_id":"r-{case_id}-acc","payload":{{"case_id":"{case_id}","check_kind":"accuracy_oracle","status":"pass","reason":null,"selected_paths":[{{"engine_id":"candidate","path_ids":["add_cpu_scalar@1.0.0+serial@1"]}}],"max_ulp":0,"bound_ratio_max":null,"invariance":null,"sha256":"{digest}","path":"blob.bin"}}}}
{{"kind":"validation_result","run_id":"src","record_id":"r-{case_id}-inv","payload":{{"case_id":"{case_id}","check_kind":"canonical_invariance","status":"pass","max_ulp":null,"bound_ratio_max":null,"invariance":{inv}}}}}
"#
        ));
    }

    body.push_str(&format!(
        r#"{{"kind":"validation_result","run_id":"src","record_id":"r-same-grad","payload":{{"case_id":"add-same","check_kind":"gradient_oracle","status":"pass","reason":null}}}}
{{"kind":"validation_result","run_id":"src","record_id":"r-mixed-grad","payload":{{"case_id":"add-mixed","check_kind":"gradient_oracle","status":"{mixed_status}","reason":"{reason}"}}}}
{{"kind":"run_summary","run_id":"src","payload":{{"completion":"complete","status":"pass","case_id":"none"}}}}
"#
    ));

    std::fs::write(root.join("report.jsonl"), body).unwrap();
}

pub(super) fn fixture_root(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ts53-elig-{label}-{}", std::process::id()))
}

fn fault_gate(fault: &str) -> Gate {
    let mut gate = Gate::clear();
    match fault {
        "skip" => gate.skipped = true,
        "reuse" => gate.reused_ready = true,
        "fence" => gate.fence_omitted = true,
        "materialize" => gate.materialized_inside = true,
        "recipe" => gate.recipe_known = false,
        "result" => gate.required_results = false,
        "checksum" => gate.checksum_match = false,
        "identity" => gate.identity_match = false,
        "debug" => gate.debug_as_release = true,
        _ => {}
    }

    gate
}

#[test]
fn every_uncertified_raw_failure_vetoes_before_oracle_kind_filter() {
    for kind in [
        "vjp",
        "gradient_state",
        "finite_difference",
        "forward_structure",
        "alias",
        "accuracy_oracle",
    ] {
        let root = fixture_root(&format!("raw-fail-{kind}"));
        mutate_and_reject(&root, kind, |report| {
            report.push_str(&format!(
                r#"{{"kind":"validation_result","run_id":"src","record_id":"raw-fault","payload":{{"case_id":"add-a","check_id":"raw-fault","check_kind":"{kind}","status":"fail","reason":"certified native error prefix is no waiver","evidence":[]}}}}"#
            ));
            report.push('\n');
        });

        let _ = std::fs::remove_dir_all(root);
    }

    let root = fixture_root("orphan-fail");
    write_passing_fixture(&root);
    let path = root.join("report.jsonl");
    let mut report = std::fs::read_to_string(&path).unwrap();
    report.push_str(r#"{"kind":"validation_result","run_id":"src","record_id":"orphan","payload":{"case_id":"unknown","check_id":"orphan","check_kind":"vjp","status":"fail","evidence":[]}}"#);
    std::fs::write(&path, report).unwrap();

    assert!(
        !load(&root, "release-cpu", &root.join("candidate"))
            .unwrap()
            .has_summary
    );

    let _ = std::fs::remove_dir_all(root);
}

#[test]
#[ignore = "requires immutable fresh certified Pow/Scalar seed cohort; no timing"]
fn actual_certified_seeds_reverify_before_correctness_source_admission() {
    let root = PathBuf::from(std::env::var("TS_VALIDATION_CERTIFIED_CHECKPOINT").unwrap());
    let candidate = root.join("cohort/train-station-candidate");

    for name in ["pow-seed", "pow-scalar-seed"] {
        let run = load(&root.join(name), "release-cpu", &candidate).unwrap();
        assert!(
            run.has_summary,
            "{name}: incomplete or uncertified raw failure"
        );
        assert!(run.checksum_match, "{name}: artifact integrity");
        assert!(run.identity_match, "{name}: candidate/profile identity");
        assert!(
            run.ops.iter().all(|operation| !operation.operation_fail),
            "{name}: independent oracle or uncertified raw failure"
        );
        assert!(
            !run.validated.is_empty(),
            "{name}: no validated dispatch paths"
        );
    }
}
