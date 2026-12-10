//! Independent byte/state gates for the candidate-only host lifecycle scopes.

use train_station_validation::CaseRequest;
use train_station_validation::worker::{
    RunKind, TimingScope, TimingTicket, WorkerOutcome, WorkerRole,
};

use crate::common::leaf_lifecycle;

#[test]
#[should_panic(expected = "graph-completed-control unexpected lifecycle proof")]
fn graph_value_checks_reject_completed_lifecycle_proofs() {
    let shape = (1, [2, 1, 1]);
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_tracking(0)
        .with_shape(shape, shape);

    let request = CaseRequest::new(
        "graph-completed-control",
        ("add", "1.0.0"),
        (Vec::new(), Vec::new()),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(ticket);

    let mut worker = super::worker(WorkerRole::Candidate);
    let outcome = worker.execute(&request).unwrap();
    worker.shutdown().unwrap();

    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = &outcome
    else {
        panic!("expected a completed lifecycle proof: {outcome:?}");
    };

    facts.verify(ticket).unwrap();
    assert!(!publications.is_empty());
    super::outcome_rows(request.case_id(), outcome);
}

#[test]
fn candidate_leaf_lifecycle_states_are_exact() {
    let mut cells = 0;
    {
        let mut worker = super::worker(WorkerRole::Candidate);
        for length in [0, 1, 17, 65537] {
            for mode in 0..8 {
                for state in 0..4 {
                    let expected = leaf_lifecycle::expected(length, mode, state);
                    let request = leaf_lifecycle::request(length, mode, state);
                    let rows = super::run(&mut worker, request.clone());

                    let mut encoded = Vec::new();
                    encoded.extend_from_slice(&1u64.to_le_bytes());
                    encoded.extend_from_slice(&((6 * length + 7) as u64).to_le_bytes());
                    encoded.extend_from_slice(&expected);
                    let expected_rows = [encoded];

                    assert_eq!(rows, expected_rows, "{}", request.case_id());

                    // State/value faults exceed exact byte comparisons, including presence at n=0.
                    for offset in [0, 3 * 4, (4 + length) * 4, expected.len() - 4] {
                        let mut fault = rows.clone();
                        fault[0][16 + offset] ^= 1;
                        assert_ne!(
                            fault, expected_rows,
                            "actual output state/value fault escaped"
                        );
                    }
                    cells += 1;
                }
            }
        }
        worker.shutdown().unwrap();
    }

    assert_eq!(cells, 128);
}

#[test]
fn native_leaf_lifecycle_timing_refuses_candidate_only_work() {
    let mut worker = super::worker(WorkerRole::Reference);

    let request = leaf_lifecycle::timed(
        &leaf_lifecycle::request(17, 1, 0),
        TimingScope::ForwardWarm,
        1,
    );

    let WorkerOutcome::Failure { message, .. } = worker.execute(&request).unwrap() else {
        panic!("native host lifecycle has no matching recipe");
    };

    // The shared literal gate runs before native input import/context creation.
    assert!(message.contains("candidate-only"), "{message}");
    worker.shutdown().unwrap();
}
