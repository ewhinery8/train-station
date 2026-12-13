use super::super::{Call, Operand, owner_block, runtime_for, setup_hold, timed_block};
use crate::worker::{CandidateRegistry, CaseRequest, TimingScope, TimingTicket, WorkerOutcome};

#[test]
fn scoped_trace_timed_region_is_disabled_and_capture_keeps_the_same_owner() {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = runtime_for(1).unwrap();
    let client = runtime.cpu_client();
    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
        let ticket = TimingTicket::new(scope, 2, 1).with_shape((1, [3, 1, 1]), (1, [3, 1, 1]));
        let request = CaseRequest::new("trace", ("mul", "1.0.0"), (Vec::new(), Vec::new()))
            .with_timing(ticket);

        let operands = [
            Operand {
                wide: false,
                half: None,
                complex: None,
                integer: false,
                values: vec![2.0, 3.0, -4.0],
                shape: vec![3],
                boolean: false,
                transposed: false,
                channels_last: false,
                index: false,
            },
            Operand {
                wide: false,
                half: None,
                complex: None,
                integer: false,
                values: vec![5.0, 6.0, 7.0],
                shape: vec![3],
                boolean: false,
                transposed: false,
                channels_last: false,
                index: false,
            },
        ];

        let call = Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &operands,
            literal: None,
        };

        runtime.clear_selected_paths();
        runtime.enter(|| {
            let mut hold = setup_hold(call, ticket).unwrap();
            assert!(runtime.selected_paths().is_empty());
            assert!(timed_block(call, ticket, &mut hold).unwrap().0 > 0);
            assert!(runtime.selected_paths().is_empty());
            assert!(!runtime.dispatch_trace_truncated());
            assert_eq!(hold.prepared[0].to_vec::<f32>().unwrap(), [2.0, 3.0, -4.0]);
            assert_eq!(hold.prepared[1].to_vec::<f32>().unwrap(), [5.0, 6.0, 7.0]);
            if scope == TimingScope::ForwardBackward {
                assert_eq!(
                    hold.prepared[0].grad().unwrap().to_vec::<f32>().unwrap(),
                    [5.0, 6.0, 7.0]
                );
                assert_eq!(
                    hold.prepared[1].grad().unwrap().to_vec::<f32>().unwrap(),
                    [2.0, 3.0, -4.0]
                );
            }

            let block = owner_block(call, ticket, None).unwrap();
            assert!(!block.paths.ids.is_empty());
            assert_eq!(runtime.cpu_client(), client);
            let captured = runtime.selected_paths();
            assert!(!captured.is_empty());
            assert!(timed_block(call, ticket, &mut hold).unwrap().0 > 0);
            assert_eq!(runtime.selected_paths(), captured);
        });
    }
}

#[test]
fn scoped_trace_cold_concurrent_empty_and_backward_scopes_capture_paths() {
    let registry = CandidateRegistry::seed().unwrap();
    for (scope, owners, elements) in [
        (TimingScope::ForwardCold, 0, 3),
        (TimingScope::ForwardWarm, 2, 3),
        (TimingScope::ForwardWarm, 0, 0),
        (TimingScope::ForwardBackward, 0, 0),
        (TimingScope::BackwardOnly, 0, 3),
        (TimingScope::RetainedBackward, 0, 3),
    ] {
        let ticket = TimingTicket::new(scope, 2, 1)
            .with_shape((1, [elements, 1, 1]), (1, [elements, 1, 1]))
            .with_owners(owners);
        let request = CaseRequest::new("trace-scopes", ("mul", "1.0.0"), (Vec::new(), Vec::new()))
            .with_timing(ticket);

        let WorkerOutcome::Timed {
            facts,
            paths,
            owner_walls,
        } = super::super::execute(&registry, &request).unwrap()
        else {
            panic!("timed trace")
        };

        assert!(facts.fence_observed() && !facts.work_skipped());
        assert_eq!(facts.worker_budget(), 1);
        assert!(!paths.is_empty(), "{scope:?}, elements {elements}");
        assert!(paths.iter().all(|path| path.workers() == 1));
        if owners == 2 {
            assert_eq!(owner_walls.len(), 2);
        }
    }
}

#[test]
fn planned_timing_preserves_empty_and_transposed_backward_work() {
    use crate::worker::TimingPattern;

    let registry = CandidateRegistry::seed().unwrap();
    let runtime = runtime_for(1).unwrap();

    for (pattern, shape) in [
        (TimingPattern::Planned, (1, [0, 1, 1])),
        (TimingPattern::PlannedTransposed, (2, [7, 7, 1])),
    ] {
        for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
            let ticket = TimingTicket::new(scope, 2, 1)
                .with_shape(shape, (0, [1; 3]))
                .with_pattern(pattern);

            let request =
                CaseRequest::new("planned-geometry", ("square", "1.0.0"), (vec![], vec![]))
                    .with_timing(ticket);

            let operands = super::super::operands_from(&registry, &request, ticket).unwrap();

            let call = Call {
                registry: &registry,
                request: &request,
                runtime: &runtime,
                operands: &operands,
                literal: None,
            };

            runtime.enter(|| {
                let mut hold = setup_hold(call, ticket).unwrap();
                assert!(hold.executable.is_some());
                if pattern == TimingPattern::PlannedTransposed {
                    assert_eq!(hold.prepared[0].layout().byte_strides(), &[4, 28]);
                } else {
                    assert_eq!(hold.prepared[0].numel(), 0);
                }

                let (elapsed, flags) = timed_block(call, ticket, &mut hold).unwrap();
                assert!(elapsed > 0);
                assert_eq!(
                    flags & super::super::super::timed_paths::FLAG_FENCE,
                    super::super::super::timed_paths::FLAG_FENCE
                );

                if scope == TimingScope::ForwardBackward {
                    assert_eq!(
                        hold.prepared[0].grad().unwrap().to_vec::<f32>().unwrap(),
                        vec![2.; hold.prepared[0].numel()]
                    );
                }
            });
        }
    }
}

fn integer_product_request(scope: TimingScope, budget: u32, owners: u32) -> CaseRequest {
    CaseRequest::new(
        "forced-integer-product",
        ("matmul_int", "1.0.0"),
        (Vec::new(), Vec::new()),
    )
    .with_timing(
        TimingTicket::new(scope, 1, budget)
            .with_shape((2, [2, 3, 1]), (2, [3, 9, 1]))
            .with_tracking(0)
            .with_owners(owners),
    )
}

#[test]
fn forced_timing_selects_the_complete_integer_schedule_and_keeps_automatic_serial() {
    let registry = CandidateRegistry::seed().unwrap();

    let grant = super::super::granted_workers(4);
    let mut schedules = vec![("serial-scalar-cleanup", 1)];
    if cfg!(feature = "parallel") && grant >= 2 {
        schedules.push(("team2-int-columns", 2));
    }
    if cfg!(feature = "parallel") && grant >= 4 {
        schedules.push(("team4-int-columns", 4));
    }

    for (scope, owners) in [
        (TimingScope::ForwardWarm, 0),
        (TimingScope::ForwardCold, 0),
        (TimingScope::ForwardWarm, 2),
    ] {
        let control = integer_product_request(scope, 4, owners);
        for (configuration, workers) in &schedules {
            // Concurrent owners share the admission domain; a full forced team
            // is not guaranteed while another owner holds part of that grant.
            // Single-owner warm/cold rows above prove every supported team.
            if owners > 1 && *workers > 1 {
                continue;
            }

            let forced = control.clone().with_force_schedule(
                ("matmul_int_cpu_portable", "1.0.0"),
                (*configuration, *workers),
            );

            let WorkerOutcome::Timed { facts, paths, .. } =
                super::super::execute(&registry, &forced).unwrap()
            else {
                panic!("completed forced timing expected")
            };

            assert!(facts.fence_observed() && !facts.work_skipped());
            assert_eq!(facts.iterations(), 1);
            assert_eq!(facts.output_bytes(), 2 * 9 * 4);
            assert!(!paths.is_empty());
            for path in &paths {
                assert_eq!(path.name(), "matmul_int_cpu_portable");
                assert_eq!(path.version(), "1.0.0");
                assert_eq!(path.configuration(), *configuration);
                assert_eq!(path.workers(), *workers);
            }
        }

        let WorkerOutcome::Timed { paths, .. } =
            super::super::execute(&registry, &control).unwrap()
        else {
            panic!("completed automatic timing expected")
        };

        assert!(!paths.is_empty());
        assert!(paths.iter().all(|path| {
            path.name() == "matmul_int_cpu_portable"
                && path.configuration() == "serial-scalar-cleanup"
                && path.workers() == 1
        }));
    }
}

#[test]
fn forced_timing_rejects_wrong_version_configuration_and_insufficient_grant() {
    let registry = CandidateRegistry::seed().unwrap();
    for (version, configuration, workers) in [
        ("9.0.0", "serial-scalar-cleanup", 1),
        ("1.0.0", "missing-configuration", 1),
        ("1.0.0", "team2-int-columns", 2),
    ] {
        for (scope, owners) in [
            (TimingScope::ForwardWarm, 0),
            (TimingScope::ForwardCold, 0),
            (TimingScope::ForwardWarm, 2),
        ] {
            let request = integer_product_request(scope, 1, owners).with_force_schedule(
                ("matmul_int_cpu_portable", version),
                (configuration, workers),
            );

            let error = super::super::execute(&registry, &request).unwrap_err();
            assert!(error.to_string().contains("forced"), "{error}");
        }
    }
}
