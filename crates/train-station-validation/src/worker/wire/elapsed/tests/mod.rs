use super::{TimedFacts, TimingMutant, TimingScope, TimingTicket};
use crate::worker::{
    CaseRequest, PathId, ProtocolLimits, TimingPattern, WorkerOutcome, decode_frame,
};

#[test]
fn timing_ticket_roundtrips_and_plain_requests_stay_untimed() {
    let plain = CaseRequest::new("case", ("add", "1.0.0"), (Vec::new(), vec![1, 2]));
    let encoded = plain.encode(ProtocolLimits::DEFAULT).unwrap();
    let (_, payload) = decode_frame(&encoded).unwrap();
    let decoded = CaseRequest::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    assert!(decoded.timing().is_none());
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 4, 1)
        .with_warmup(3)
        .with_mutant(TimingMutant::OmitFence)
        .with_pattern(TimingPattern::Transposed)
        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
    let timed = plain.with_timing(ticket);
    let encoded = timed.encode(ProtocolLimits::DEFAULT).unwrap();
    let (_, payload) = decode_frame(&encoded).unwrap();
    let decoded = CaseRequest::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    assert_eq!(decoded.timing(), Some(ticket));
    for tag in 0..=22 {
        let pattern = TimingPattern::from_u8(tag).unwrap();
        let request = CaseRequest::new("pattern", ("fmod", "1.0.0"), (Vec::new(), Vec::new()))
            .with_timing(ticket.with_pattern(pattern));
        let encoded = request.encode(ProtocolLimits::DEFAULT).unwrap();
        let (_, payload) = decode_frame(&encoded).unwrap();
        let decoded = CaseRequest::decode(payload, ProtocolLimits::DEFAULT).unwrap();
        assert_eq!(decoded.timing().unwrap().pattern(), pattern);
    }
    assert!(TimingPattern::from_u8(23).is_none());
}

#[test]
fn timed_facts_roundtrip() {
    let facts = TimedFacts::new(20, (8, 32, 48, 32))
        .with_output(16, 4)
        .with_grant(8, 2)
        .with_isa(3)
        .with_flags(4 | 32);
    let frame = facts_frame(&facts, &[]);
    let (_, payload) = decode_frame(&frame).unwrap();
    let (_, outcome) = WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    let WorkerOutcome::Timed {
        facts: decoded,
        owner_walls,
        paths,
    } = outcome
    else {
        panic!("timed tag");
    };
    assert_eq!(decoded, facts);
    assert!(owner_walls.is_empty());
    assert_eq!(
        paths[0].identifier(),
        "add_cpu_avx2@1.0.0+serial-scalar-cleanup@1"
    );
    assert!(decoded.fence_observed());
    assert!(decoded.debug_build());
    assert!(!decoded.bandwidth_known());
}

#[test]
fn unknown_native_admission_roundtrips_without_becoming_budget_or_one() {
    let facts = TimedFacts::new(20, (0, 0, 0, 0)).with_grant(24, 0);
    let frame = facts_frame(&facts, &[]);
    let (_, payload) = decode_frame(&frame).unwrap();
    let (_, WorkerOutcome::Timed { facts: decoded, .. }) =
        WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap()
    else {
        panic!("timed facts")
    };
    assert_eq!(decoded.worker_budget(), 24);
    assert_eq!(decoded.admitted_workers(), 0);
    assert_eq!(decoded, facts);
}

#[test]
fn timed_owner_walls_roundtrip() {
    let facts = TimedFacts::new(11, (1, 2, 3, 4)).with_output(8, 2);
    let walls = vec![11u64, 12, 13];
    let frame = facts_frame(&facts, &walls);
    let (_, payload) = decode_frame(&frame).unwrap();
    let (_, outcome) = WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    let WorkerOutcome::Timed {
        facts: decoded,
        owner_walls,
        ..
    } = outcome
    else {
        panic!("timed tag");
    };
    assert_eq!(decoded, facts);
    assert_eq!(owner_walls, walls);
}

fn facts_frame(facts: &TimedFacts, owner_walls: &[u64]) -> Vec<u8> {
    WorkerOutcome::Timed {
        facts: *facts,
        owner_walls: owner_walls.to_vec(),
        paths: vec![PathId::with_schedule(
            ("add_cpu_avx2", "1.0.0"),
            ("serial-scalar-cleanup", 1),
        )],
    }
    .encode("case", ProtocolLimits::DEFAULT)
    .unwrap()
}
