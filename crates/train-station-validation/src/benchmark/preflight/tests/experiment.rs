use train_station::CpuThreading;

use super::super::experiment::requests::{bind, receipt};
use super::super::frozen::{seed_fixture, staged, values_fixture};
use crate::worker::stages::Stage;
use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket};

#[test]
fn generated_convolution_experiment_expansion_keeps_inputs_and_backward_seed_unmaterialized() {
    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        for pattern in [TimingPattern::Repeated, TimingPattern::ConvChannelsLast] {
            let source = generated_convolution(scope, pattern);
            let mut census = super::super::census::Census::default();
            census.insert(&source, "workload-conv-layouts").unwrap();
            assert_eq!(census.rows.len(), 3);

            for row in census.rows.values() {
                assert_eq!(row.fixture_kind, "generated-unbound");
                assert_eq!(row.fixture_bytes, 0);
                assert!(row.fixture_sha256.is_empty());
                assert_eq!(row.ticket, format!("{:?}", source.timing()));
                assert_eq!(row.operation, source.operation_name());
                assert!(!row.completed);
            }

            for (arm, force) in [
                ("control", "arm-conv-pack-control"),
                ("trial", "arm-conv-pack-run"),
            ] {
                let bound = bind(&source, ("trial-conv-pack", arm, force));
                assert_eq!(bound.timing(), source.timing());
                assert_eq!(bound.attributes(), source.attributes());
                assert!(bound.fixture().is_empty());
                assert!(bound.seed().is_none());

                let row = &census.rows[&(
                    bound.case_id().into(),
                    scope.as_str().into(),
                    source.timing().unwrap().workers(),
                )];
                assert_eq!(row.force, force);
                assert_eq!(
                    row.payload_sha256,
                    super::super::census::digest(
                        &bound.encode(super::super::frozen::LIMITS).unwrap()
                    )
                );
            }
        }
    }
}

#[test]
fn renamed_controls_cannot_replace_a_trial_and_stage_diagnostics_require_every_completed_phase() {
    let source = add(TimingScope::ForwardWarm);
    let mut census = super::super::census::Census::default();
    census.insert(&source, "workload-add-gate").unwrap();

    let matrix =
        super::super::matrix::Matrix::read(&[crate::benchmark::preflight::catalog_path()]).unwrap();

    super::super::experiment::bindings::admit(&matrix, &mut census);
    assert!(!census.unresolved.contains_key("workload-selection"));
    assert!(!census.unresolved.contains_key("trial-ceiling"));

    for row in census.rows.values_mut().filter(|row| {
        matches!(
            row.force.as_str(),
            "arm-ceiling-8" | "arm-ceiling-16" | "arm-ceiling-32"
        )
    }) {
        row.force = "arm-ceiling-control".into();
    }

    super::super::experiment::bindings::admit(&matrix, &mut census);
    assert!(census.unresolved.contains_key("trial-ceiling"));

    let diagnostic = source.with_force_path("arm-step-stages", "1.0.0");
    assert!(
        receipt(
            &diagnostic,
            "candidate",
            b"B3G_STAGES forward=4 loss=4 backward=4 update=4\n"
        )
        .is_ok()
    );

    for malformed in [
        b"".as_slice(),
        b"B3G_STAGES forward=4 loss=4 backward=0 update=4\n",
        b"B3G_STAGES forward=4 loss=4 backward=x update=4\n",
    ] {
        assert!(receipt(&diagnostic, "candidate", malformed).is_err());
    }

    let tuning = CaseRequest::new(
        "arm-tuning-receipt",
        ("graph_probe", "1.0.0"),
        (19u32.to_le_bytes().to_vec(), vec![]),
    )
    .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1))
    .with_force_path("arm-tuning-existing", "1.0.0");

    assert!(
        receipt(
            &tuning,
            "candidate",
            b"B3G_TUNING origin=synthetic-analytical fixture_hits=3\n"
        )
        .is_ok()
    );

    for malformed in [
        b"".as_slice(),
        b"B3G_TUNING origin=synthetic-analytical fixture_hits=0\n",
        b"B3G_TUNING origin=measured fixture_hits=3\n",
        b"B3G_TUNING origin=synthetic-analytical fixture_hits=x\n",
    ] {
        assert!(receipt(&tuning, "candidate", malformed).is_err());
    }
}

#[test]
fn changing_add_binds_both_shapes_and_preserves_distinct_exact_memo_controls() {
    let mut census = super::super::census::Census::default();
    super::super::experiment::requests::resolve(&mut census).unwrap();
    assert_eq!(census.rows.len(), 6);
    assert_eq!(
        census
            .rows
            .values()
            .filter(|row| row.force == "arm-memo-on")
            .count(),
        2
    );
    assert_eq!(
        census
            .rows
            .values()
            .filter(|row| row.force == "arm-memo-off")
            .count(),
        2
    );
    assert!(
        census
            .rows
            .values()
            .all(|row| row.case_id.contains("workload-changing-add"))
    );
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn practical_experiments_three_roles_complete_all_mutation_store_and_epilogue_controls() {
    let mut requests = Vec::new();

    for source in super::super::practical::smoke_requests().unwrap() {
        if source.timing().unwrap().scope() != TimingScope::ForwardWarm {
            continue;
        }

        let opcode = u32::from_le_bytes(source.attributes()[..4].try_into().unwrap());
        let (definition, control, trial) = match opcode {
            31 => (
                "trial-epilogue",
                "arm-epilogue-control",
                "arm-epilogue-fused",
            ),
            32 => (
                "trial-stream-store",
                "arm-stream-control",
                "arm-stream-store",
            ),
            33 => (
                "trial-destination",
                "arm-destination-control",
                "arm-destination-reuse",
            ),
            _ => continue,
        };

        requests.push(bind(&source, (definition, "control", control)));
        requests.push(bind(&source, (definition, "trial", trial)));
    }

    assert_eq!(requests.len(), 18);
    crate::benchmark::preflight::tests::lifecycle_tests::run(
        &requests,
        "arm-practical-experiments",
    );
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn runtime_experiments_three_roles_complete_seeded_team_memo_spin_and_changing_shapes() {
    let mut requests = Vec::new();

    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
        let source = add(scope);
        for force in [
            "arm-memo-on",
            "arm-memo-off",
            "arm-shell-on",
            "arm-shell-off",
            "arm-backward-control",
            "arm-backward-indexed",
            "arm-team-gate-8192",
            "arm-team-gate-65536",
            "arm-spin-0",
            "arm-spin-64",
            "arm-spin-256",
            "arm-spin-1024",
        ] {
            requests.push(bind(&source, ("arm-runtime", "trial", force)));
        }
    }

    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 3, 4)
        .with_tracking(0)
        .with_pattern(crate::worker::TimingPattern::AlternatingShape);
    let stages = crate::worker::stages::StageSet::new(
        CpuThreading::HelpersAllowed,
        [16, 17]
            .into_iter()
            .map(|count| {
                Stage::new(
                    vec![],
                    values_fixture(&[vec![count], vec![count]], ("f32", 0), false),
                    None,
                )
            })
            .collect(),
    );
    let changing = CaseRequest::new(
        "arm-changing-add",
        ("add", "1.0.0"),
        (
            vec![],
            stages.encode(ticket, super::super::frozen::LIMITS).unwrap(),
        ),
    )
    .with_run_kind(crate::worker::RunKind::DispatchProof)
    .with_timing(ticket);

    for force in ["arm-memo-off", "arm-memo-on"] {
        requests.push(bind(&changing, ("arm-runtime", "trial", force)));
    }

    assert_eq!(requests.len(), 26);
    crate::benchmark::preflight::tests::lifecycle_tests::run(&requests, "arm-runtime-experiments");
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn remaining_experiments_three_roles_complete_cache_placement_and_flat_linear_controls() {
    let mut requests = Vec::new();
    let handoff = super::super::lifecycle::handoff(("workload-ingest-38500000", 17), 2, 1).unwrap();

    for (arm, force) in [("control", "arm-cache-control"), ("trial", "arm-cache-256")] {
        requests.push(bind(&handoff, ("trial-cache-cap", arm, force)));
    }

    let cohort = super::super::lifecycle::two_processes((2, false), (true, 4)).unwrap();
    for (arm, force) in [
        ("control", "arm-placement-control"),
        ("trial", "arm-placement-unpinned"),
        ("trial", "arm-placement-pinned"),
    ] {
        let request = bind(&cohort, ("trial-placement", arm, force));
        assert_eq!(super::super::two_processes::count(&request), Some(2));
        requests.push(request);
    }

    for rows in [1, 64] {
        for dtype in ["f32", "f64"] {
            let source = staged(
                (
                    format!("arm-linear-rows{rows}-{dtype}"),
                    if dtype == "f64" {
                        "linear_f64"
                    } else {
                        "linear"
                    },
                ),
                Stage::new(
                    vec![],
                    values_fixture(
                        &[vec![rows, 784], vec![128, 784], vec![128]],
                        (dtype, 7),
                        false,
                    ),
                    Some(seed_fixture(&[rows, 128], dtype)),
                ),
                (
                    CpuThreading::CallerOnly,
                    TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(7),
                ),
            )
            .unwrap();
            for (arm, force) in [
                ("control", "arm-linear-control"),
                ("trial", "arm-linear-flat"),
            ] {
                requests.push(bind(&source, ("trial-linear-dw", arm, force)));
            }
        }
    }

    assert_eq!(requests.len(), 13);
    crate::benchmark::preflight::tests::lifecycle_tests::run(
        &requests,
        "arm-remaining-experiments",
    );
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn packing_experiments_three_roles_complete_convolution_and_matmul_seeded_work() {
    let mut requests = Vec::new();

    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
        let source = convolution(scope);

        for (control, trial) in [
            ("arm-conv-pack-control", "arm-conv-pack-run"),
            ("arm-native-pack-control", "arm-native-pack"),
        ] {
            for (arm, force) in [("control", control), ("trial", trial)] {
                requests.push(bind(&source, ("arm-packing", arm, force)));
            }
        }

        let backward = scope == TimingScope::ForwardBackward;
        let tracking = if backward { 3 } else { 0 };

        let source = staged(
            (format!("arm-matmul-{}", scope.as_str()), "matmul"),
            Stage::new(
                vec![],
                values_fixture(&[vec![65, 67], vec![67, 69]], ("f32", tracking), false),
                backward.then(|| seed_fixture(&[65, 69], "f32")),
            ),
            (
                CpuThreading::HelpersAllowed,
                TimingTicket::new(scope, 1, 4).with_tracking(tracking),
            ),
        )
        .unwrap();

        for (arm, force) in [
            ("control", "arm-native-pack-control"),
            ("trial", "arm-native-pack"),
        ] {
            requests.push(bind(&source, ("arm-packing", arm, force)));
        }
    }

    let source = generated_convolution(
        TimingScope::ForwardBackward,
        TimingPattern::ConvChannelsLast,
    );
    let prepared = super::super::execute::prepare(&source).unwrap();
    requests.push(source.clone());

    for (arm, force) in [
        ("control", "arm-conv-pack-control"),
        ("trial", "arm-conv-pack-run"),
    ] {
        let request = bind(&source, ("arm-generated-packing", arm, force));
        let observed = super::super::execute::prepare(&request).unwrap();
        assert_eq!(observed.fixture(), prepared.fixture());
        assert_eq!(observed.seed(), prepared.seed());
        assert_eq!(observed.attributes(), prepared.attributes());
        assert_eq!(observed.timing(), prepared.timing());
        requests.push(request);
    }

    assert_eq!(requests.len(), 15);
    crate::benchmark::preflight::tests::lifecycle_tests::run(&requests, "arm-packing-experiments");
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn tuning_experiments_three_roles_read_existing_analytical_fixtures_without_online_replay() {
    use crate::benchmark::preflight::tests::lifecycle_tests::workload_fixtures;

    let Some(directory) = workload_fixtures() else {
        return;
    };
    let mut requests = Vec::new();

    for name in ["mlp_relu", "cnn_include_pad"] {
        let source = conditioned_workload(&directory, name);
        for (arm, force) in [
            ("control", "arm-tuning-control"),
            ("trial", "arm-tuning-existing"),
        ] {
            requests.push(bind(&source, ("arm-tuning-fixtures", arm, force)));
        }
    }

    assert_eq!(requests.len(), 4);
    crate::benchmark::preflight::tests::lifecycle_tests::run(&requests, "arm-tuning-fixtures");
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn step_and_backhaul_experiments_three_roles_complete_every_seeded_update_phase() {
    use crate::benchmark::preflight::tests::lifecycle_tests::workload_fixtures;

    let Some(directory) = workload_fixtures() else {
        return;
    };
    let source = conditioned_workload(&directory, "mlp_relu");
    let mut requests = Vec::new();

    for (definition, control, trial) in [
        ("trial-step-cost", "arm-step-control", "arm-step-stages"),
        (
            "trial-backward",
            "arm-backward-control",
            "arm-backward-indexed",
        ),
        ("trial-shell", "arm-shell-off", "arm-shell-on"),
    ] {
        for (arm, force) in [("control", control), ("trial", trial)] {
            requests.push(bind(&source, (definition, arm, force)));
        }
    }

    assert_eq!(requests.len(), 6);
    crate::benchmark::preflight::tests::lifecycle_tests::run(&requests, "arm-step-and-backhaul");
}

#[cfg(feature = "libtorch-reference")]
fn conditioned_workload(directory: &std::path::Path, name: &str) -> CaseRequest {
    let manifest = std::fs::read_to_string(directory.join("requests.tsv")).unwrap();
    let fields = manifest
        .lines()
        .skip(1)
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .find(|fields| fields[1] == name && fields[4] == "1")
        .unwrap_or_else(|| panic!("missing native-conditioned {name} worker1 fixture"));

    let source = super::super::workloads::frame(directory, &fields).unwrap();
    super::super::execute::prepare(
        &source.with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0)),
    )
    .unwrap()
}

#[cfg(feature = "libtorch-reference")]
fn convolution(scope: TimingScope) -> CaseRequest {
    let backward = scope == TimingScope::ForwardBackward;
    let tracking = if backward { 3 } else { 0 };
    staged(
        (format!("arm-convolution-{}", scope.as_str()), "conv2d"),
        Stage::new(
            crate::contract::ConvWords([1, 1, 1, 1, 1, 1, 1, 0]).encode(),
            values_fixture(
                &[vec![1, 16, 19, 23], vec![32, 16, 3, 3]],
                ("f32", tracking),
                false,
            ),
            backward.then(|| seed_fixture(&[1, 32, 19, 23], "f32")),
        ),
        (
            CpuThreading::HelpersAllowed,
            TimingTicket::new(scope, 1, 4).with_tracking(tracking),
        ),
    )
    .unwrap()
}

fn generated_convolution(scope: TimingScope, pattern: TimingPattern) -> CaseRequest {
    CaseRequest::new(
        format!("b3-generated-convolution-{}-{pattern:?}", scope.as_str()),
        ("conv2d", "1.0.0"),
        (
            crate::contract::ConvWords([1, 1, 1, 1, 1, 1, 1, 0]).encode(),
            vec![],
        ),
    )
    .with_timing(
        TimingTicket::new(scope, 1, 1)
            .with_tracking(3)
            .with_pattern(pattern)
            .with_shape((3, [4, 5, 7]), (3, [8, 4, 3])),
    )
}

fn add(scope: TimingScope) -> CaseRequest {
    let backward = scope == TimingScope::ForwardBackward;
    let tracking = if backward { 3 } else { 0 };
    staged(
        (format!("arm-add-{}", scope.as_str()), "add"),
        Stage::new(
            vec![],
            values_fixture(&[vec![8193], vec![8193]], ("f32", tracking), false),
            backward.then(|| seed_fixture(&[8193], "f32")),
        ),
        (
            CpuThreading::HelpersAllowed,
            TimingTicket::new(scope, 1, 4).with_tracking(tracking),
        ),
    )
    .unwrap()
}
