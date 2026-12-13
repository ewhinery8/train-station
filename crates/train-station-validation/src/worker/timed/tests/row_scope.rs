//! Candidate owner/setup coverage of every new row arm and backward clock.
use train_station::Runtime;
use train_station::runtime::CpuExecutionOptions;

use super::super::{
    Call, Graph, byte_len, execute, finish, fresh_graph, operands_from, setup_hold, work,
};
use crate::worker::{
    CandidateRegistry, CaseRequest, TimingPattern, TimingScope, TimingTicket, WorkerOutcome,
};

fn request(
    (pattern, path, projected): (u32, u32, bool),
    (scope, shape, transposed): (TimingScope, [usize; 2], bool),
) -> CaseRequest {
    let attributes = [10, pattern, path, u32::from(projected), 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let fixture = crate::developer::structured::row_epoch_fixture(
        &[shape.to_vec(), vec![1, shape[1]]],
        transposed,
        1,
    );

    CaseRequest::new(
        "row-scope-owner",
        ("graph_probe", "1.0.0"),
        (attributes, fixture.encode().unwrap()),
    )
    .with_timing(
        TimingTicket::new(scope, 2, 1)
            .with_warmup(1)
            .with_tracking(3)
            .with_shape(
                (2, [shape[0] as u32, shape[1] as u32, 1]),
                (2, [1, shape[1] as u32, 1]),
            )
            .with_pattern(if transposed {
                TimingPattern::Transposed
            } else {
                TimingPattern::Repeated
            }),
    )
}

fn graph_owner(graph: &Graph, shape: [usize; 2], (pattern, projected): (u32, bool)) {
    assert_eq!(graph.inputs.len(), 2);
    assert_eq!(graph.projections.len(), usize::from(projected));
    assert_eq!(
        byte_len(&graph.output) + graph.projections.iter().map(byte_len).sum::<u64>(),
        (shape.iter().product::<usize>() * 4 * (1 + usize::from(projected))) as u64
    );

    let added = graph.inputs[0].add(&graph.inputs[1]).unwrap();
    let expected = if matches!(pattern, 3 | 5) {
        added.softmax(if pattern >= 5 { 0 } else { -1 })
    } else {
        added.log_softmax(if pattern >= 5 { 0 } else { -1 })
    }
    .unwrap();

    assert_eq!(
        graph
            .output
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        "single terminal seed must select row output"
    );

    if projected {
        assert_eq!(
            graph.projections[0].to_vec::<f32>().unwrap(),
            added.to_vec::<f32>().unwrap()
        );
    }

    assert_eq!(
        graph.seed.to_vec::<f32>().unwrap(),
        (0..graph.output.numel())
            .map(|index| ((index % 7) as f32 - 3.0) * 0.125)
            .collect::<Vec<_>>()
    );
}

#[test]
#[allow(clippy::print_stdout)]
fn all_new_candidate_row_scopes_own_requested_primals_and_publish_leaf_gradients() {
    let registry = CandidateRegistry::seed().unwrap();

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let (mut completed, mut backward_owners) = (0, 0);
    for shape in [[1, 7], [4, 65]] {
        for transposed in [false, true] {
            for pattern in 3..=6 {
                for path in 0..=2 {
                    for projected in [false, true] {
                        for scope in [
                            TimingScope::ForwardWarm,
                            TimingScope::ForwardBackward,
                            TimingScope::BackwardOnly,
                            TimingScope::RetainedBackward,
                        ] {
                            let request =
                                request((pattern, path, projected), (scope, shape, transposed));
                            let ticket = request.timing().unwrap();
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

                                let fresh = fresh_graph(call, scope).unwrap();
                                let graph = if scope == TimingScope::RetainedBackward {
                                    hold.retained.as_ref()
                                } else {
                                    fresh.as_ref()
                                };

                                if let Some(graph) = graph {
                                    graph_owner(graph, shape, (pattern, projected));
                                    backward_owners += 1;
                                }

                                if matches!(
                                    scope,
                                    TimingScope::ForwardWarm | TimingScope::ForwardBackward
                                ) {
                                    assert!(hold.retained.is_none());
                                }

                                let iteration =
                                    work(call, ticket, (&mut hold, fresh.as_ref())).unwrap();

                                let elements = shape.iter().product::<usize>();
                                let forward = elements * 4 * (1 + usize::from(projected));
                                let gradients = (elements + shape[1]) * 4;
                                let expected = match scope {
                                    TimingScope::ForwardWarm => forward,
                                    TimingScope::ForwardBackward => forward + gradients,
                                    _ => gradients,
                                } as u64;

                                assert_eq!(
                                    iteration.tensors.iter().map(byte_len).sum::<u64>(),
                                    expected
                                );

                                if matches!(
                                    scope,
                                    TimingScope::BackwardOnly | TimingScope::RetainedBackward
                                ) {
                                    assert_eq!(iteration.tensors.len(), 2);
                                    assert_eq!(iteration.tensors[0].shape(), shape);
                                    assert_eq!(iteration.tensors[1].shape(), [1, shape[1]]);
                                }

                                finish(ticket.mutant(), iteration).unwrap();
                            });

                            let WorkerOutcome::Timed { facts, .. } =
                                execute(&registry, &request).unwrap()
                            else {
                                panic!("candidate row clock did not complete")
                            };

                            let elements = shape.iter().product::<usize>();
                            let forward = elements * 4 * (1 + usize::from(projected));
                            let gradients = (elements + shape[1]) * 4;
                            let expected = match scope {
                                TimingScope::ForwardWarm => forward,
                                TimingScope::ForwardBackward => forward + gradients,
                                _ => gradients,
                            } as u64;

                            assert_eq!(
                                facts.output_bytes(),
                                expected,
                                "{pattern}/{path}/{projected}/{scope:?}/{transposed}"
                            );

                            assert!(
                                facts.kernel_ns() > 0
                                    && facts.fence_observed()
                                    && !facts.materialized_inside()
                                    && !facts.work_skipped()
                            );

                            completed += 1;
                        }
                    }
                }
            }
        }
    }

    assert_eq!((completed, backward_owners), (384, 192));
    println!(
        "candidate-row-scopes completed={completed} actual_backward_owners={backward_owners} publication_bytes=pass projection_leases=pass single_terminal_seed=pass fail=0"
    );
}
