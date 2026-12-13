use super::verify_timed;
use crate::worker::{CaseRequest, RunKind, TimedFacts, TimingScope, TimingTicket, WorkerOutcome};

#[test]
fn only_a_declared_cold_stateful_import_can_materialize_inputs_inside() {
    let cold = TimingTicket::new(TimingScope::ForwardCold, 3, 1);
    let warm = TimingTicket::new(TimingScope::ForwardWarm, 3, 1);
    let workload = CaseRequest::new(
        "workload",
        ("graph_probe", "1.0.0"),
        (19u32.to_le_bytes().to_vec(), b"TSPF".to_vec()),
    )
    .with_timing(cold);
    let facts = TimedFacts::new(100, (0, 0, 0, 0))
        .with_output(8, 3)
        .with_grant(1, 1)
        .with_flags(4 | 64);
    let outcome = WorkerOutcome::Timed {
        facts,
        owner_walls: vec![],
        paths: vec![],
    };
    assert!(verify_timed(&workload, &outcome).is_ok());
    assert!(verify_timed(&workload.with_timing(warm), &outcome).is_err());
    let ordinary =
        CaseRequest::new("add", ("add", "1.0.0"), (vec![], b"TSPF".to_vec())).with_timing(cold);
    assert!(verify_timed(&ordinary, &outcome).is_err());
}

#[test]
fn timed_intake_rejects_proof_labels_wrong_counts_budgets_and_missing_fences() {
    let request = CaseRequest::new("paired", ("add", "1.0.0"), (vec![], vec![]))
        .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 3, 1));
    let facts = TimedFacts::new(100, (0, 0, 0, 0))
        .with_output(8, 3)
        .with_grant(1, 1)
        .with_flags(4);
    let outcome = |facts| WorkerOutcome::Timed {
        facts,
        owner_walls: vec![],
        paths: vec![],
    };

    assert!(verify_timed(&request, &outcome(facts)).is_ok());
    assert!(
        verify_timed(
            &request.clone().with_run_kind(RunKind::DispatchProof),
            &outcome(facts)
        )
        .is_err()
    );
    assert!(verify_timed(&request, &outcome(facts.with_output(8, 2))).is_err());
    assert!(verify_timed(&request, &outcome(facts.with_grant(2, 2))).is_err());

    for flags in [0, 4 | 8, 4 | 16, 4 | 64] {
        assert!(verify_timed(&request, &outcome(facts.with_flags(flags))).is_err());
    }
}

#[test]
fn delivered_failures_roundtrip_and_preserve_their_diagnostics() {
    let request = CaseRequest::new("failure", ("add", "1.0.0"), (vec![], vec![]));

    for error in [
        crate::ValidationError::setup("staged leaf identity differs from tracking demand"),
        crate::ValidationError::operation(train_station::ErrorKind::Dtype, "wrong dtype")
            .with_mutation_atomic(false),
    ] {
        let outcome = WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().into(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        };

        let bytes = outcome.encode(request.case_id(), super::LIMITS).unwrap();
        let (_, payload) = crate::worker::decode_frame_with(&bytes, super::LIMITS).unwrap();

        assert_eq!(
            WorkerOutcome::decode(payload, super::LIMITS).unwrap().1,
            outcome
        );

        let actual = super::strict_reimport(&request, &outcome, &bytes).unwrap_err();
        assert_eq!(actual.kind(), error.kind());
        assert_eq!(actual.message(), error.message());
        assert_eq!(actual.operation_kind(), error.operation_kind());
        assert_eq!(actual.mutation_atomic(), error.mutation_atomic());

        let different = CaseRequest::new("swapped", ("add", "1.0.0"), (vec![], vec![]));
        assert!(
            super::strict_reimport(&different, &outcome, &bytes)
                .unwrap_err()
                .message()
                .contains("strict re-import")
        );

        let mut wrong_kind = bytes.clone();
        wrong_kind[5] = crate::worker::MessageKind::Reply.as_u8();
        assert!(
            super::strict_reimport(&request, &outcome, &wrong_kind)
                .unwrap_err()
                .message()
                .contains("strict re-import")
        );

        let mut wrong_outcome = bytes.clone();
        *wrong_outcome.last_mut().unwrap() ^= 1;
        assert!(
            super::strict_reimport(&request, &outcome, &wrong_outcome)
                .unwrap_err()
                .message()
                .contains("strict re-import")
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn controller_native_timed_forward_and_process_cold_requests_reimport() {
    use crate::benchmark::scopes::WorkItem;
    use crate::worker::stages::StageSet;

    for scope in [
        TimingScope::ProcessCold,
        TimingScope::ForwardCold,
        TimingScope::ForwardWarm,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let mut item = WorkItem::base("add_f64-tiny-serial".into(), "add_f64", "tiny");
        item.workers = 1;
        item.scope = scope;
        item.rank_b = 1;
        item.dims_b = item.dims_a;

        let generated = crate::benchmark::timing::request(&item, (1, 0, 0));
        let ticket = generated.timing().unwrap();
        let stages = StageSet::new(
            train_station::runtime::CpuThreading::HelpersAllowed,
            vec![crate::worker::stage_snapshot(&generated).unwrap()],
        );

        item.exact = Some(
            CaseRequest::new(
                &item.case_id,
                ("add_f64", "1.0.0"),
                (vec![], stages.encode(ticket, super::LIMITS).unwrap()),
            )
            .with_run_kind(
                if matches!(
                    scope,
                    TimingScope::ForwardBackward
                        | TimingScope::BackwardOnly
                        | TimingScope::RetainedBackward
                ) {
                    RunKind::Vjp
                } else {
                    RunKind::Forward
                },
            ),
        );

        let outer = crate::benchmark::timing::request(&item, (1, 0, 0));
        let inner = crate::benchmark::timing::frozen::invocation_request(&outer).unwrap();

        assert_eq!(
            inner.timing().unwrap().scope(),
            if scope == TimingScope::ProcessCold {
                TimingScope::ForwardCold
            } else {
                scope
            }
        );

        let request = crate::benchmark::timing::reference_request(&inner);
        let outcome = crate::worker::probe_native_timed(&request).unwrap();
        let bytes = outcome.encode(request.case_id(), super::LIMITS).unwrap();
        let decoded = super::strict_reimport(&request, &outcome, &bytes).unwrap();
        assert!(matches!(decoded, WorkerOutcome::Timed { .. }));

        assert_eq!(
            super::verify_timed(&request, &decoded)
                .unwrap()
                .iterations(),
            1
        );
    }
}
