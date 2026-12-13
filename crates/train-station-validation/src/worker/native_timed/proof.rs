//! Untimed native lifecycle receipts. Timed native results expose metadata, not host values.

use std::sync::Barrier;

use crate::ValidationError;
use crate::worker::{CaseRequest, CompletedFacts, WorkerOutcome};

pub(super) fn outcome(
    request: &CaseRequest,
    output_bytes: u64,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::setup("native proof requires ticket"))?;
    let facts = CompletedFacts::new(ticket, vec![ticket.iterations()], output_bytes)
        .with_observations(
            (
                crate::worker::timed_paths::granted_workers(ticket.workers()),
                0,
            ),
            crate::worker::timed_paths::FLAG_FENCE | crate::worker::wire::proof::RETIRED,
        );

    facts.verify(ticket)?;
    Ok(WorkerOutcome::Completed {
        facts,
        publications: Vec::new(),
        paths: Vec::new(),
    })
}

pub(super) fn cold(
    request: &CaseRequest,
    mut invoke: impl FnMut() -> Result<u64, ValidationError>,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("proof ticket");

    for _ in 0..ticket.warmup() {
        invoke()?;
    }
    let mut bytes = 0;
    for _ in 0..ticket.iterations() {
        bytes = invoke()?;
    }

    outcome(request, bytes)
}

pub(super) fn owners(request: &CaseRequest) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("proof ticket");
    let start = Barrier::new(ticket.owners() as usize);
    let child = request.clone().with_timing(ticket.with_owners(1));

    let results = std::thread::scope(|scope| {
        let joins: Vec<_> = (0..ticket.owners())
            .map(|_| {
                let start = &start;
                let child = &child;
                scope.spawn(move || {
                    start.wait();
                    super::run_timed(child)
                })
            })
            .collect();

        joins
            .into_iter()
            .map(|join| {
                join.join().unwrap_or_else(|_| {
                    Err(ValidationError::process("native proof owner panicked"))
                })
            })
            .collect::<Vec<_>>()
    });

    let mut calls = Vec::with_capacity(results.len());
    let mut bytes = None;
    let mut flags = u8::MAX;
    let mut effective = 0;
    let mut captured = None;

    for result in results {
        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = result?
        else {
            return Err(ValidationError::process("native owner returned timing"));
        };

        facts.verify(child.timing().expect("child ticket"))?;
        facts.verify_publications(&publications)?;

        let actual = (facts.slots().to_vec(), publications);
        if captured
            .as_ref()
            .is_some_and(|expected| expected != &actual)
        {
            return Err(ValidationError::process(
                "native owner numeric publications differ",
            ));
        }

        captured = Some(actual);
        calls.extend_from_slice(facts.owner_calls());

        if bytes.is_some_and(|bytes| bytes != facts.output_bytes()) {
            return Err(ValidationError::process("native owner publication differs"));
        }

        bytes = Some(facts.output_bytes());
        flags &= facts.flags();
        effective = facts.effective_workers();
    }

    let facts = CompletedFacts::new(
        ticket,
        calls,
        bytes.ok_or_else(|| ValidationError::process("native proof has no owner"))?,
    )
    .with_observations((effective, 0), flags);

    let (slots, publications) =
        captured.ok_or_else(|| ValidationError::process("native proof has no captured owner"))?;
    let facts = facts.with_slots(slots);
    facts.verify(ticket)?;
    facts.verify_publications(&publications)?;

    Ok(WorkerOutcome::Completed {
        facts,
        publications,
        paths: Vec::new(),
    })
}

#[cfg(test)]
mod tests;
