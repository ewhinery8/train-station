#![allow(clippy::print_stdout)]

use train_station::tensor::Layout;

use super::paths;
use crate::correctness::cases::registered_kernel_paths;
use crate::correctness::cases_catalog::host_has_feature;
use crate::correctness::oracle::enumerate_force_configs_with;
use crate::correctness::{SeedCase, seed_cases_for};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, IsolatedWorker, RunKind, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[test]
fn fused_selectors_exercise_every_declared_half_obligation() {
    let rows = crate::correctness::dtype_half::ledger_rows();
    for family in crate::correctness::fused_training::FAMILIES {
        let cases = seed_cases_for(family, true).unwrap();
        for dtype in ["f16", "bf16"] {
            for case in cases.iter().filter(|case| {
                case.gap
                    && case
                        .fixture
                        .bases()
                        .first()
                        .is_some_and(|base| base.dtype() == dtype)
            }) {
                assert!(
                    case.obligation_ids
                        .iter()
                        .all(|id| id.contains(&format!("/{dtype}/"))),
                    "{} lost its stored dtype: {:?}",
                    case.case_id,
                    case.obligation_ids
                );
            }

            for order in [0, 1] {
                assert!(
                    cases.iter().any(|case| {
                        case.derivative_order == order
                            && case
                                .fixture
                                .bases()
                                .first()
                                .is_some_and(|base| base.dtype() == dtype)
                    }),
                    "{family}/{dtype}/{order} has no public cases"
                );
            }
        }

        for row in rows.iter().filter(|row| row.family() == *family) {
            for check in row.checks() {
                assert!(
                    cases.iter().any(|case| {
                        case.obligation_ids.iter().any(|id| id == row.id())
                            && case.checks.contains(check)
                    }),
                    "{} missing {check:?}",
                    row.id()
                );
            }
        }
    }
}

#[test]
fn lerp_forcing_keeps_packed_paths_and_broadcasts_use_the_scalar_owner() {
    let cases = seed_cases_for("lerp", false).unwrap();

    for scenario in ["contiguous", "broadcast", "empty"] {
        let case = cases.iter().find(|case| case.scenario == scenario).unwrap();
        let selected = paths("lerp", &case.fixture, &case.attributes).unwrap();

        assert!(selected.iter().any(|path| path.feature.is_none()));
        assert_eq!(
            selected.iter().any(|path| path.feature.is_some()),
            scenario == "contiguous"
        );
    }
}

fn worker() -> IsolatedWorker {
    let path = std::env::var_os("TS_CANDIDATE_WORKER")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let mut path = std::env::current_exe().unwrap();
            path.pop();
            path.pop();
            path.push("train-station-candidate");
            path
        });

    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&path, config).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();
    worker
}

fn prefix_zero() -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (name, shape) in [
        ("query", [0, 2, 4]),
        ("key", [1, 3, 4]),
        ("value", [1, 3, 5]),
    ] {
        let layout = Layout::from_shape(&shape, 4).unwrap();
        bases.push(StorageBase::new(
            name,
            shape.to_vec(),
            (0..layout.numel())
                .flat_map(|_| 1.0f32.to_le_bytes())
                .collect(),
        ));
        tensors.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: layout.byte_strides().to_vec(),
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

#[test]
fn attention_owner_guards_force_actual_empty_and_normal_paths() {
    let family = "scaled_dot_product_attention";
    let cases = seed_cases_for(family, false).unwrap();
    let mut worker = worker();

    for scenario in [
        "q3_k7_d5_v3",
        "gqa_ratio_4",
        "gqa_equal_heads",
        "empty_queries",
        "empty_keys",
        "empty_values_unused_mask",
        "zero_prefix_normal",
    ] {
        let template = cases
            .iter()
            .find(|case| {
                case.derivative_order == 0
                    && case.scenario
                        == if scenario == "zero_prefix_normal" {
                            "q3_k7_d5_v3"
                        } else {
                            scenario
                        }
            })
            .unwrap();

        let fixture = if scenario == "zero_prefix_normal" {
            prefix_zero()
        } else {
            template.fixture.clone()
        };
        let empty = scenario.starts_with("empty_");
        let listed = paths(family, &fixture, &template.attributes).unwrap();

        // Grouped heads run the fused kernels, as every F32 call without dropout does.
        assert_eq!(listed.len(), if empty { 1 } else { 3 });

        assert_eq!(
            listed
                .iter()
                .all(|path| path.name.starts_with("attention_empty_")),
            empty
        );

        let configs =
            enumerate_force_configs_with(family, 4, &fixture, &template.attributes).unwrap();

        assert_eq!(configs.len(), listed.len());

        for config in configs.iter().filter(|config| config.available) {
            let request = CaseRequest::new(
                scenario,
                (family, "1.0.0"),
                (template.attributes.clone(), fixture.encode().unwrap()),
            )
            .with_force_path(&config.name, &config.version);
            let WorkerOutcome::Checked { paths, .. } = worker.execute(&request).unwrap() else {
                panic!("forced source path not checked")
            };

            assert!(
                paths
                    .iter()
                    .any(|path| path.name() == config.name && path.version() == config.version),
                "{scenario} expected{config:?}, observed{paths:?}"
            );
        }
    }

    worker.shutdown().unwrap();
    let expanded = seed_cases_for(family, true).unwrap();
    let forced_empty: Vec<_> = expanded
        .iter()
        .filter(|case| case.scenario.starts_with("empty_") && case.force_path.is_some())
        .collect();

    // Six empty scenarios (three batched), each at both derivative orders.
    assert_eq!(forced_empty.len(), 12);
    assert!(
        forced_empty
            .iter()
            .all(|case| case.path == "attention_empty_cpu_scalar"
                && case.force_path.as_ref().unwrap().0 == "attention_empty_cpu_scalar")
    );
    assert!(
        cases
            .iter()
            .filter(|case| case.scenario.starts_with("empty_"))
            .all(|case| case.path == "attention_empty_cpu_scalar")
    );
}

fn seed_words(case: &SeedCase) -> Option<Vec<u32>> {
    case.seed
        .as_ref()
        .map(|values| values.iter().map(|value| value.to_bits()).collect())
}

fn execute_forced(worker: &mut IsolatedWorker, case: &SeedCase) {
    let (name, version) = case.force_path.as_ref().unwrap();
    let mut request = CaseRequest::new(
        &case.case_id,
        (&case.family, "1.0.0"),
        (case.attributes.clone(), case.fixture.encode().unwrap()),
    )
    .with_force_path(name, version);

    if case.derivative_order == 1 {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(
                case.fixture.tensors()[0]
                    .shape()
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect(),
                case.seed
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ));
    }
    let outcome = worker.execute(&request).unwrap();
    let WorkerOutcome::Checked { paths, .. } = outcome else {
        panic!("{}: {outcome:?}", case.case_id)
    };

    assert!(
        paths
            .iter()
            .any(|path| path.name() == name && path.version() == version),
        "{} requested{name}@{version}, actual{paths:?}",
        case.case_id
    );
}

#[test]
// Acceptance evidence reports only completed forced requests, including actual ISA gaps.
fn normalization_complete_generated_forced_copies_execute_without_eligibility_abort() {
    let mut worker = worker();

    for (family, expected_base) in [("layer_norm", 109), ("rms_norm", 97)] {
        let f32_cases = |cases: Vec<crate::correctness::cases::SeedCase>| {
            cases
                .into_iter()
                .filter(|case| {
                    case.fixture
                        .bases()
                        .first()
                        .is_none_or(|base| base.dtype() == "f32")
                })
                .collect::<Vec<_>>()
        };

        let base = f32_cases(seed_cases_for(family, false).unwrap());
        let expanded = f32_cases(seed_cases_for(family, true).unwrap());
        let registered = registered_kernel_paths(family).unwrap();

        assert_eq!(base.len(), expected_base);
        assert_eq!(
            expanded
                .iter()
                .filter(|case| case.force_path.is_none())
                .count(),
            base.len()
        );

        let (mut preserved, mut copies, mut executed, mut deferred) = (0, 0, 0, 0);
        for original in &base {
            let kept = expanded
                .iter()
                .find(|case| case.case_id == original.case_id && case.force_path.is_none())
                .unwrap();

            assert_eq!(kept.fixture, original.fixture);
            assert_eq!(kept.attributes, original.attributes);
            assert_eq!(seed_words(kept), seed_words(original));
            assert_eq!(kept.derivative_order, original.derivative_order);
            preserved += 1;

            // Import actual views: this independent check exercises Tensor layout semantics,
            // rather than reusing the descriptor predicate under test.
            let imported = original.fixture.import().unwrap();
            let packed = imported.iter().all(|tensor| {
                tensor.dtype().identity() == train_station::F32_DTYPE.identity()
                    && tensor.layout().is_contiguous()
                    && tensor.layout().element_stride() == 4
            });

            for path in &registered {
                let id = format!("{}-{}-{}", original.case_id, path.name, path.version);
                let copied = expanded.iter().find(|case| case.case_id == id);

                // A refusal is judged once at its baseline path; it has no forced copies.
                let legal = !original.expected_error && (path.feature.is_none() || packed);

                assert_eq!(copied.is_some(), legal, "{id}: packed={packed}");
                let Some(copied) = copied else { continue };

                assert_eq!(copied.fixture, original.fixture);
                assert_eq!(copied.attributes, original.attributes);
                assert_eq!(seed_words(copied), seed_words(original));
                assert_eq!(copied.derivative_order, original.derivative_order);
                copies += 1;

                let available = host_has_feature(path.feature.as_deref());
                assert_eq!(copied.gap, !available, "{id}");

                if !available {
                    deferred += 1;
                    continue;
                }

                execute_forced(&mut worker, copied);
                executed += 1;
            }
        }

        assert_eq!(expanded.len(), preserved + copies);
        assert_eq!(copies, executed + deferred);

        println!(
            "norm-full-copies family={family} base_preserved={preserved} forced_copies={copies} actual_executed={executed} hardware_deferred={deferred} unexpected_ineligible=0 requested_alias_observed={executed}"
        );
    }

    worker.shutdown().unwrap();
}

#[test]
fn host_alias_forced_copies_preserve_baselines_and_execute_eligible_paths() {
    use crate::correctness::{CheckKind, CheckStatus};

    let mut worker = worker();

    for family in ["contiguous_host", "masked_select_host"] {
        let base = seed_cases_for(family, false).unwrap();
        let expanded = seed_cases_for(family, true).unwrap();
        let kept: Vec<_> = expanded
            .iter()
            .filter(|case| case.force_path.is_none())
            .collect();

        assert!(!base.is_empty());
        assert_eq!(kept.len(), base.len());

        for original in &base {
            let retained = kept
                .iter()
                .find(|case| case.case_id == original.case_id)
                .unwrap();

            assert_eq!(retained.fixture, original.fixture);
            assert_eq!(retained.attributes, original.attributes);
            assert_eq!(retained.checks, original.checks);
            assert_eq!(retained.obligation_ids, original.obligation_ids);
            assert_eq!(retained.path, original.path);
            assert_eq!(retained.gap, original.gap);
            assert_eq!(retained.expected_error, original.expected_error);
            assert_eq!(retained.derivative_order, original.derivative_order);
            assert_eq!(seed_words(retained), seed_words(original));
        }

        let (mut executed, mut vector, mut deferred) = (0, 0, 0);
        for case in expanded.iter().filter(|case| case.force_path.is_some()) {
            if case.gap {
                deferred += 1;
                continue;
            }

            let rows = crate::correctness::execute::run_case(
                (&mut worker, &mut None),
                case,
                (false, None),
            )
            .unwrap();

            assert!(!rows.is_empty(), "{}", case.case_id);
            assert!(
                rows.iter().all(|row| row.status != CheckStatus::Fail),
                "{}",
                case.case_id
            );

            for kind in [CheckKind::AccuracyOracle, CheckKind::Dispatch] {
                assert!(
                    rows.iter()
                        .any(|row| row.kind == kind && row.status == CheckStatus::Pass),
                    "{} missing {kind:?}",
                    case.case_id
                );
            }

            let (name, version) = case.force_path.as_ref().unwrap();
            assert!(
                rows.iter()
                    .flat_map(|row| &row.paths)
                    .any(|path| path.name() == name && path.version() == version),
                "{}",
                case.case_id
            );

            executed += 1;
            vector += usize::from(name.ends_with("_sse") || name.ends_with("_avx2"));
        }
        assert!(executed > 0);

        let host = train_station::runtime::CpuFeatures::detect();
        if (family == "contiguous_host" && host.sse2()) || (host.avx2() && host.fma()) {
            assert!(vector > 0, "{family} lost every applicable specialist");
        }

        println!(
            "host-alias family={family} baselines={} executed={executed} vector={vector} hardware_deferred={deferred}",
            base.len()
        );
    }

    worker.shutdown().unwrap();
}

#[test]
fn host_alias_ineligible_views_keep_scalar_paths_and_reject_planted_vector_forces() {
    let mut worker = worker();

    for (family, scenario, kernel, feature) in [
        (
            "contiguous_host",
            "bool_transposed",
            "copy_host_cpu_sse",
            "sse2",
        ),
        (
            "contiguous_host",
            "bool_expanded",
            "copy_host_cpu_avx2",
            "avx2",
        ),
        (
            "masked_select_host",
            "bool_transposed_source",
            "masked_select_cpu_avx2",
            "avx2",
        ),
    ] {
        let cases = seed_cases_for(family, false).unwrap();
        let case = cases.iter().find(|case| case.scenario == scenario).unwrap();
        let selected = paths(family, &case.fixture, &case.attributes).unwrap();

        assert_eq!(selected.len(), 1, "{family}/{scenario}");
        assert!(selected[0].feature.is_none());

        let configurations =
            enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes).unwrap();
        assert!(!configurations.is_empty());
        assert!(
            configurations
                .iter()
                .all(|config| config.name == selected[0].name)
        );

        if !host_has_feature(Some(feature)) {
            continue;
        }

        let request = CaseRequest::new(
            &case.case_id,
            (case.contract.name(), case.contract.semantic_version()),
            (case.attributes.clone(), case.fixture.encode().unwrap()),
        )
        .with_force_path(kernel, "1.0.0");
        assert!(matches!(
            worker.execute(&request).unwrap(),
            WorkerOutcome::Failure { .. }
        ));
    }

    worker.shutdown().unwrap();
}
