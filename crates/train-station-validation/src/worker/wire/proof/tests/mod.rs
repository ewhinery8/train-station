use super::{CompletedFacts, FENCED, RETIRED};
use crate::worker::{
    CaseRequest, EncodedTensor, ProtocolLimits, RunKind, TimingScope, TimingTicket, WorkerOutcome,
    decode_frame,
};

#[test]
fn lifecycle_wire_roundtrip_is_distinct_from_timed_and_rejects_trailing_data() {
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 2, 1).with_owners(2);
    let request = CaseRequest::new("proof", ("mul", "1.0.0"), (vec![], vec![]))
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);

    let limits = ProtocolLimits::DEFAULT;
    let encoded = request.encode(limits).unwrap();
    let (_, payload) = decode_frame(&encoded).unwrap();
    assert_eq!(CaseRequest::decode(payload, limits).unwrap(), request);

    let facts = CompletedFacts::new(ticket, vec![2, 2], 8)
        .with_observations((1, 1), FENCED | RETIRED)
        .with_slots(vec![crate::worker::PublicationSlot::new(
            (0, crate::worker::PublicationRole::Output, 0),
            (1, vec![2], "cpu".to_string()),
            Some(0),
        )]);

    let outcome = WorkerOutcome::Completed {
        facts,
        publications: vec![EncodedTensor::new(vec![2], vec![0; 8])],
        paths: vec![],
    };

    let frame = outcome.encode("proof", limits).unwrap();
    let (_, payload) = decode_frame(&frame).unwrap();
    let (case, decoded) = WorkerOutcome::decode(payload, limits).unwrap();
    assert_eq!(case, "proof");
    assert_eq!(decoded, outcome);

    let mut trailing = payload.to_vec();
    trailing.push(0);
    assert!(WorkerOutcome::decode(&trailing, limits).is_err());

    for length in [2, 8, payload.len() - 1] {
        assert!(WorkerOutcome::decode(&payload[..length], limits).is_err());
    }

    assert!(
        CaseRequest::new("no-ticket", ("mul", "1.0.0"), (vec![], vec![]))
            .with_run_kind(RunKind::DispatchProof)
            .encode(limits)
            .is_err()
    );
}

#[test]
fn lifecycle_receipt_rejects_changed_scope_counts_fence_and_final_retirement() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1);
    for (calls, flags) in [
        (vec![2], FENCED),
        (vec![2], RETIRED),
        (vec![0], FENCED | RETIRED),
        (vec![1], FENCED | RETIRED),
        (vec![2, 2], FENCED | RETIRED),
        (vec![2], FENCED | RETIRED | 8),
        (vec![2], FENCED | RETIRED | 16),
        (vec![2], FENCED | RETIRED | 64),
    ] {
        assert!(
            CompletedFacts::new(ticket, calls, 4)
                .with_observations((1, 1), flags)
                .verify(ticket)
                .is_err()
        );
    }

    let facts = CompletedFacts::new(ticket, vec![2], 4).with_observations((1, 1), FENCED | RETIRED);
    facts.verify(ticket).unwrap();

    assert!(
        facts
            .verify(TimingTicket::new(TimingScope::ForwardCold, 2, 1))
            .is_err()
    );
    assert!(facts.verify(ticket.with_warmup(1)).is_err());
}
