//! The typed `arange` wire has no timed path; the fixed constructor wire keeps its own.
use super::super::operands_from;
use crate::ValidationErrorKind;
use crate::contract::{ConstructionWords, RangeKind, RangePlacement, TypedArange};
use crate::worker::{CandidateRegistry, CaseRequest, TimingScope, TimingTicket};

fn timed(version: &str, attributes: Vec<u8>) -> (CaseRequest, TimingTicket) {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1);
    let request = CaseRequest::new(
        "construction-timing",
        ("arange", version),
        (attributes, vec![]),
    )
    .with_timing(ticket);

    (request, ticket)
}

#[test]
fn construction_typed_arange_is_refused_by_the_timed_operand_path() {
    let registry = CandidateRegistry::seed().unwrap();
    let typed =
        TypedArange::try_new(RangeKind::I64, [0, 4, 1], (None, RangePlacement::Unplaced)).unwrap();
    let (request, ticket) = timed("typed-1.0.0", typed.encode());
    let refused = operands_from(&registry, &request, ticket).err().unwrap();
    assert_eq!(refused.kind(), ValidationErrorKind::Setup);

    let legacy = ConstructionWords([4, 0, 0, 0, 4, 1]).encode();
    let (request, ticket) = timed("1.0.0", legacy);
    assert!(
        operands_from(&registry, &request, ticket)
            .unwrap()
            .is_empty()
    );
}
