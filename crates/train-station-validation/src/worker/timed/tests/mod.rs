pub(super) mod arithmetic;
pub(super) mod arithmetic_backward;
pub(super) mod div_floor;
pub(super) mod div_floor_half;
pub(super) mod div_floor_integer;
pub(super) mod div_trunc;
pub(super) mod equality_tests;
pub(super) mod floor_remainder_half;
pub(super) mod fmod;
pub(super) mod fmod_backward;
pub(super) mod inequality;
pub(super) mod mixed_div_floor;
pub(super) mod proof_tests;
pub(super) mod receipt_tests;
pub(super) mod remainder;
pub(super) mod remainder_integer;
pub(super) mod row_scope;
pub(super) mod stages_tests;
pub(super) mod test_support;
pub(super) mod trace;
pub(super) mod value;
pub(super) mod workload;

use train_station::Runtime;
use train_station::runtime::CpuExecutionOptions;

use super::{Call, build_graph, execute, finish, materialize, operands_from, setup_hold, work};
use crate::worker::{
    CandidateRegistry, CaseRequest, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};

#[test]
fn one_sided_timed_graph_requests_only_selected_derivative() {
    use train_station::BackwardOptions;

    let registry = CandidateRegistry::seed().unwrap();
    let runtime = serial_runtime();
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
        .with_shape((1, [2, 1, 1]), (1, [2, 1, 1]))
        .with_tracking(2);
    let request = CaseRequest::new("right-only", ("mul", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(ticket);
    let operands = operands_from(&registry, &request, ticket).unwrap();

    runtime
        .enter(|| {
            let graph = build_graph(
                Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &operands,
                    literal: None,
                },
                &[],
            )?;
            runtime.clear_selected_paths();
            graph
                .output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(graph.seed.clone())
                        .with_retain(false),
                )
                .map_err(crate::contract::operation_error)?;

            assert!(graph.inputs[0].grad().is_none());
            assert!(graph.inputs[1].grad().is_some());

            let adjoints = runtime
                .selected_paths()
                .iter()
                .filter(|path| path.name == "adjoint_pointwise_cpu")
                .count();
            assert_eq!(adjoints, 1);
            Ok::<(), crate::ValidationError>(())
        })
        .unwrap();
}

fn serial_runtime() -> Runtime {
    Runtime::builder()
        .dispatch_trace_limit(64)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn timed(operation: &str, ticket: TimingTicket) -> WorkerOutcome {
    let registry = CandidateRegistry::seed().unwrap();
    let request = CaseRequest::new("case", (operation, "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(ticket);
    execute(&registry, &request).unwrap()
}

#[test]
fn timed_add_records_selected_path_traffic() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 4, 1)
        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
    let WorkerOutcome::Timed { facts, paths, .. } = timed("add", ticket) else {
        panic!("timed");
    };
    assert!(facts.flops() > 0 && facts.logical_bytes() > 0);
    assert!(facts.fence_observed() && !facts.materialized_inside() && !facts.work_skipped());
    assert!(paths.iter().any(|path| path.name().starts_with("add_cpu_")));
}

#[test]
fn timed_integer_cast_uses_i32_leaves_and_the_registered_cast_contract() {
    let registry = CandidateRegistry::seed().unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_tracking(0)
        .with_shape((1, [8, 1, 1]), (0, [1, 1, 1]));
    let request = CaseRequest::new(
        "cast_int-tiny-serial",
        ("cast", "1.0.0"),
        (vec![3, 0, 0, 0, 0, 0, 0, 0], Vec::new()),
    )
    .with_timing(ticket);

    let operands = operands_from(&registry, &request, ticket).unwrap();

    assert_eq!(
        materialize(&operands).unwrap()[0].dtype().identity().name,
        "i32"
    );

    let WorkerOutcome::Timed { facts, .. } = execute(&registry, &request).unwrap() else {
        panic!("cast returned no timing facts");
    };
    assert!(facts.fence_observed());
    assert_eq!(facts.output_bytes(), 64);
}

#[cfg(feature = "parallel")]
#[test]
fn timed_worker_budget_matches_runtime_facts_and_native_descriptor() {
    use crate::worker::timed_paths::granted_workers;

    let available = granted_workers(0);
    for requested in [0, 1, 2, 8, 16, 24, u32::MAX] {
        let expected = if requested == 0 {
            available
        } else {
            requested.min(available)
        };

        let runtime = super::runtime_for(requested).unwrap();
        assert_eq!(
            runtime
                .cpu_executor()
                .client_worker_limit(runtime.cpu_client()),
            expected as usize,
            "requested budget {requested}",
        );

        let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, requested)
            .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
        let WorkerOutcome::Timed { facts, paths, .. } = timed("add", ticket) else {
            panic!("timed budget");
        };
        assert_eq!(facts.worker_budget(), expected);
        assert!(facts.admitted_workers() <= expected);
        assert!(!paths.is_empty());
        assert!(paths.iter().all(|path| path.workers() <= expected));
        #[cfg(feature = "libtorch-reference")]
        {
            let descriptor = crate::worker::ffi::ConfigurationDescriptor::cpu_threads(
                granted_workers(ticket.workers()),
            );
            assert_eq!(descriptor.thread_count, expected);
        }
    }
}

#[test]
fn copy_and_sum_timing_complete_their_declared_work() {
    let copy = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
    let WorkerOutcome::Timed { facts, .. } = timed("copy", copy) else {
        panic!("copy timing");
    };
    assert!(facts.fence_observed() && !facts.work_skipped());

    let registry = CandidateRegistry::seed().unwrap();
    let runtime = serial_runtime();
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
    let request = CaseRequest::new("copy-training", ("copy", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(ticket);

    let operands = operands_from(&registry, &request, ticket).unwrap();

    runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &operands,
            literal: None,
        };

        let mut hold = setup_hold(call, ticket).unwrap();
        let fenced = work(call, ticket, (&mut hold, None)).unwrap();
        finish(ticket.mutant(), fenced).unwrap();
        assert!(hold.prepared[0].grad().is_none());
        assert_eq!(
            hold.prepared[1].grad().unwrap().to_vec::<f32>().unwrap(),
            vec![1.0; 8]
        );
    });

    let sum = TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
        .with_shape((1, [8, 1, 1]), (0, [1, 1, 1]));
    let WorkerOutcome::Timed { facts, .. } = timed("sum", sum) else {
        panic!("sum timing");
    };
    assert!(facts.fence_observed() && !facts.work_skipped());
}

#[test]
fn large_copy_training_reuses_prepared_leaves_within_default_backing_budget() {
    let n = 1 << 24;
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
        .with_shape((1, [n, 1, 1]), (1, [n, 1, 1]));
    let WorkerOutcome::Timed { facts, .. } = timed("copy", ticket) else {
        panic!("large copy training");
    };
    assert!(facts.fence_observed() && !facts.work_skipped());
}

#[test]
fn backward_only_builds_graph_and_seed_before_the_clock() {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = serial_runtime();
    let ticket = TimingTicket::new(TimingScope::BackwardOnly, 1, 1)
        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
    let request =
        CaseRequest::new("add-bo", ("add", "1.0.0"), (Vec::new(), Vec::new())).with_timing(ticket);

    let operands = operands_from(&registry, &request, ticket).unwrap();

    runtime
        .enter(|| {
            let graph = build_graph(
                Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &operands,
                    literal: None,
                },
                &[],
            )?;

            assert!(!runtime.selected_paths().is_empty());
            assert_eq!(graph.seed.shape(), graph.output.shape());
            Ok::<(), crate::ValidationError>(())
        })
        .unwrap();

    let WorkerOutcome::Timed { facts, .. } = timed("add", ticket) else {
        panic!("timed");
    };
    assert!(facts.fence_observed() && facts.output_bytes() > 0);
}

#[test]
fn timing_mutants_are_observed_not_self_reported() {
    use crate::benchmark::{Gate, judge};
    let shape = ((1, [8, 1, 1]), (1, [8, 1, 1]));
    let warm = TimingTicket::new(TimingScope::ForwardWarm, 2, 1).with_shape(shape.0, shape.1);
    let WorkerOutcome::Timed { facts, .. } = timed(
        "add",
        warm.with_mutant(TimingMutant::MaterializeInsideTimer),
    ) else {
        panic!("timed");
    };

    assert!(facts.materialized_inside());
    assert!(
        !judge(Gate {
            materialized_inside: true,
            ..Gate::clear()
        })
        .oracle_eligible
    );

    // Backward scopes build host leaves by contract; that is not the warm mutant.
    let backward = TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
        .with_shape(shape.0, shape.1)
        .with_mutant(TimingMutant::MaterializeInsideTimer);
    let WorkerOutcome::Timed { facts, .. } = timed("add", backward) else {
        panic!("timed");
    };
    assert!(!facts.materialized_inside() && facts.fence_observed());

    for (mutant, check) in [
        (TimingMutant::SkipWork, 0u8),
        (TimingMutant::ReuseReady, 1),
        (TimingMutant::OmitFence, 2),
    ] {
        let WorkerOutcome::Timed { facts, .. } = timed("add", warm.with_mutant(mutant)) else {
            panic!("timed");
        };

        let observed = [
            facts.work_skipped(),
            facts.reused_ready(),
            !facts.fence_observed(),
        ];

        assert!(observed[usize::from(check)], "{mutant:?}");
    }
}

#[test]
fn bool_family_times_and_fences() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_shape((1, [16, 1, 1]), (1, [16, 1, 1]));
    for operation in ["logical_and", "eq"] {
        let outcome = if operation == "eq" {
            let shape = [16usize];
            let bases = ["left", "right"]
                .into_iter()
                .map(|id| {
                    crate::StorageBase::typed(
                        id,
                        "f32",
                        (shape.to_vec(), 1f32.to_le_bytes().repeat(16)),
                    )
                })
                .collect();
            let tensors = ["left", "right"]
                .into_iter()
                .map(|id| {
                    crate::FixtureTensor::new(
                        id,
                        crate::TensorLayout {
                            shape: shape.to_vec(),
                            byte_strides: vec![4],
                            byte_offset: 0,
                        },
                        crate::TensorIdentity {
                            base_id: id.into(),
                            leaf_id: None,
                            view_recipe: crate::ViewRecipe::Identity,
                        },
                    )
                })
                .collect();
            execute(
                &CandidateRegistry::seed().unwrap(),
                &CaseRequest::new(
                    "bool-eq",
                    ("eq", "1.0.0"),
                    (
                        vec![],
                        crate::Fixture::new(bases, tensors).encode().unwrap(),
                    ),
                )
                .with_timing(ticket.with_tracking(0)),
            )
            .unwrap()
        } else {
            timed(operation, ticket)
        };

        let WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("timed");
        };
        assert!(
            facts.fence_observed() && facts.output_bytes() == 16,
            "{operation}"
        );
    }
}

#[test]
fn irregular_and_changing_shapes_are_real_prepared_inputs() {
    let registry = CandidateRegistry::seed().unwrap();
    let irregular = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_shape((2, [4, 4, 1]), (2, [4, 4, 1]))
        .with_pattern(TimingPattern::Transposed);
    let request = CaseRequest::new("irregular", ("add", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(irregular);

    let operands = operands_from(&registry, &request, irregular).unwrap();
    let prepared = materialize(&operands).unwrap();
    assert!(!prepared[0].layout().is_contiguous());

    let WorkerOutcome::Timed { facts, .. } = timed("add", irregular) else {
        panic!("irregular timing");
    };
    assert!(facts.fence_observed() && !facts.materialized_inside());

    let changing = TimingTicket::new(TimingScope::ForwardWarm, 3, 1)
        .with_shape((2, [8, 2, 1]), (2, [8, 2, 1]))
        .with_pattern(TimingPattern::AlternatingShape);
    let changing_request = CaseRequest::new("changing", ("add", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(changing);

    let changing_operands = operands_from(&registry, &changing_request, changing).unwrap();
    let runtime = serial_runtime();

    runtime
        .enter(|| {
            let call = Call {
                registry: &registry,
                request: &changing_request,
                runtime: &runtime,
                operands: &changing_operands,
                literal: None,
            };
            let mut hold = setup_hold(call, changing)?;
            for expected in [&[8usize, 2][..], &[2usize, 8][..]] {
                let outputs = work(call, changing, (&mut hold, None))?;
                assert_eq!(outputs.tensors[0].shape(), expected);
                finish(changing.mutant(), outputs)?;
            }
            Ok::<(), crate::ValidationError>(())
        })
        .unwrap();

    let WorkerOutcome::Timed { facts, .. } = timed("add", changing) else {
        panic!("changing timing");
    };
    assert!(facts.fence_observed() && !facts.materialized_inside());

    let repeated = changing.with_pattern(TimingPattern::AlternatingEqualShape);
    let WorkerOutcome::Timed {
        facts: repeated_facts,
        ..
    } = timed("add", repeated)
    else {
        panic!("equal-shape timing");
    };
    assert_eq!(facts.flops(), repeated_facts.flops());
    assert_eq!(facts.logical_bytes(), repeated_facts.logical_bytes());
}
