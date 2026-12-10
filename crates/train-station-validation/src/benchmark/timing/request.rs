//! Exact candidate requests and matched reference work share one timing lifecycle.

use crate::worker::{CaseRequest, TimingMutant, TimingScope, TimingTicket};

use super::super::scopes::WorkItem;
use super::literal::Literal;

pub(in crate::benchmark) fn request(item: &WorkItem, budget: (u32, u16, u32)) -> CaseRequest {
    // A per-row literal (`fmod`, `add`, `sub`, `mul`, `div`) is sent in every scope, so a
    // scope without a literal clock is refused instead of silently timing generated operands.
    let exact_literal = if crate::worker::is_exact_literal_binary(item.operation) {
        item.scope == TimingScope::ForwardWarm
            || (item.operation == "div_trunc"
                && item.scope == TimingScope::ForwardBackward
                && item.literal.is_some())
    } else {
        crate::worker::is_literal_binary_row(item.operation, item.literal.is_some())
    };
    let ticket = ticket(item, budget);
    if let Some(exact) = &item.exact {
        let mut request = CaseRequest::new(
            item.case_id.clone(),
            (exact.operation_name(), exact.semantic_version()),
            (exact.attributes().to_vec(), exact.fixture().to_vec()),
        )
        .with_run_kind(exact.run_kind())
        .with_timing(ticket);
        if let Some(seed) = exact.seed() {
            request = request.with_seed(seed.clone());
        }
        if let Some(path) = exact.force_path() {
            request = if let (Some(configuration), Some(workers)) =
                (path.configuration(), path.workers())
            {
                request.with_force_schedule((path.name(), path.version()), (configuration, workers))
            } else {
                request.with_force_path(path.name(), path.version())
            };
        }
        return request;
    }
    CaseRequest::new(
        item.case_id.clone(),
        (item.operation, "1.0.0"),
        (
            item.attributes.to_vec(),
            if exact_literal {
                Literal::of(item)
                    .and_then(|literal| literal.encode(item))
                    .expect("scheduled literal fixtures fit the timing protocol")
            } else {
                Vec::new()
            },
        ),
    )
    .with_timing(ticket)
}

pub(in crate::benchmark) fn ticket(
    item: &WorkItem,
    (iterations, warmup, owners): (u32, u16, u32),
) -> TimingTicket {
    TimingTicket::new(item.scope, iterations, item.workers)
        .with_warmup(warmup)
        .with_mutant(TimingMutant::None)
        .with_owners(owners)
        .with_tracking(item.tracking)
        .with_pattern(item.pattern)
        .with_shape((item.rank_a, item.dims_a), (item.rank_b, item.dims_b))
}

pub(in crate::benchmark) fn reference_request(candidate: &CaseRequest) -> CaseRequest {
    let mut reference = CaseRequest::new(
        candidate.case_id(),
        (candidate.operation_name(), candidate.semantic_version()),
        (
            candidate.attributes().to_vec(),
            candidate.fixture().to_vec(),
        ),
    )
    .with_run_kind(candidate.run_kind());
    if let Some(seed) = candidate.seed() {
        reference = reference.with_seed(seed.clone());
    }
    if let Some(ticket) = candidate.timing() {
        reference = reference.with_timing(ticket);
    }
    reference
}
