//! A proof runs the existing lifecycle and cannot publish elapsed timing facts.

use super::super::{Clock, execute};
use crate::worker::{
    CandidateRegistry, CaseRequest, RunKind, TimingMutant, TimingPattern, TimingScope,
    TimingTicket, WorkerOutcome,
};

fn request(scope: TimingScope, pattern: TimingPattern, owners: u32) -> CaseRequest {
    CaseRequest::new(
        "b3-lifecycle-proof",
        ("mul", "1.0.0"),
        (Vec::new(), Vec::new()),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(
        TimingTicket::new(scope, 2, 1)
            .with_warmup(1)
            .with_owners(owners)
            .with_shape((2, [2, 3, 1]), (2, [2, 3, 1]))
            .with_pattern(pattern)
            .with_tracking(
                if matches!(
                    scope,
                    TimingScope::ForwardBackward
                        | TimingScope::BackwardOnly
                        | TimingScope::RetainedBackward
                ) {
                    3
                } else {
                    0
                },
            ),
    )
}

#[test]
fn dispatch_proof_runs_warm_backward_retained_cold_alternation_and_fanout_without_clock() {
    let registry = CandidateRegistry::seed().unwrap();
    for (scope, pattern, owners) in [
        (TimingScope::ForwardWarm, TimingPattern::Repeated, 1),
        (TimingScope::ForwardBackward, TimingPattern::Repeated, 1),
        (TimingScope::BackwardOnly, TimingPattern::Repeated, 1),
        (TimingScope::RetainedBackward, TimingPattern::Repeated, 1),
        (TimingScope::ForwardCold, TimingPattern::Repeated, 1),
        (TimingScope::ForwardWarm, TimingPattern::AlternatingShape, 1),
        (TimingScope::ForwardWarm, TimingPattern::Repeated, 2),
    ] {
        let request = request(scope, pattern, owners);

        assert!(Clock::for_request(&request).start().is_none());
        let WorkerOutcome::Completed {
            facts,
            publications,
            paths,
        } = execute(&registry, &request).unwrap()
        else {
            panic!("proof returned an elapsed timing sample");
        };

        facts.verify(request.timing().unwrap()).unwrap();
        assert_eq!(facts.owner_calls(), vec![2; owners as usize]);
        assert!(!publications.is_empty(), "{scope:?}");
        assert!(facts.output_bytes() > 0);
        assert!(!paths.is_empty());
    }
}

#[test]
fn dispatch_proof_refuses_omitted_work_fence_and_reused_result() {
    let registry = CandidateRegistry::seed().unwrap();
    for mutant in [
        TimingMutant::SkipWork,
        TimingMutant::OmitFence,
        TimingMutant::ReuseReady,
        TimingMutant::MaterializeInsideTimer,
    ] {
        let request = request(TimingScope::ForwardWarm, TimingPattern::Repeated, 1);

        let ticket = request.timing().unwrap().with_mutant(mutant);
        assert!(
            execute(&registry, &request.with_timing(ticket)).is_err(),
            "{mutant:?}"
        );
    }
}

#[test]
fn worker_proof_refuses_to_certify_process_launch_and_exit() {
    let registry = CandidateRegistry::seed().unwrap();
    let request = request(TimingScope::ProcessCold, TimingPattern::Repeated, 1);
    let error = execute(&registry, &request).unwrap_err();
    assert!(error.message().contains("fresh process and exit receipt"));
}

#[test]
fn dispatch_proof_uses_the_signed_nonunit_row_cotangent() {
    let shape = [1usize, 7];

    let fixture =
        crate::developer::structured::row_epoch_fixture(&[shape.to_vec(), vec![1, 7]], false, 1);

    let attributes = [10u32, 3, 0, 0, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let request = CaseRequest::new(
        "b3-signed-row-proof",
        ("graph_probe", "1.0.0"),
        (attributes, fixture.encode().unwrap()),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
            .with_tracking(3)
            .with_shape((2, [1, 7, 1]), (2, [1, 7, 1])),
    );

    let registry = CandidateRegistry::seed().unwrap();
    let ticket = request.timing().unwrap();
    let operands = super::super::operands_from(&registry, &request, ticket).unwrap();
    let runtime = super::super::runtime_for(1).unwrap();

    runtime.enter(|| {
        let call = super::super::Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &operands,
            literal: None,
        };

        let graph = super::super::build_graph(call, &[]).unwrap();
        assert_eq!(
            graph.seed.to_vec::<f32>().unwrap(),
            [-0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375]
        );
    });

    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = execute(&registry, &request).unwrap()
    else {
        panic!("row proof returned timing");
    };

    facts.verify(ticket).unwrap();
    assert_eq!(publications.len(), 3);
    assert_eq!(publications[1].bytes(), publications[2].bytes());

    assert!(
        publications[1]
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| f32::from_le_bytes(*word) < 0.0)
    );
}
