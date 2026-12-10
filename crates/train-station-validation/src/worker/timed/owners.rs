//! In-process concurrent owner timing for tiny-op scaling.
//!
//! Every owner builds its runtime, prepares, and warms up, then waits on one
//! start barrier and times a single wall-clock block.

use std::sync::Barrier;

use super::super::timed_paths::{Block, FLAG_FENCE, OBSERVED_FLAGS, facts, path_sum};
use super::super::wire::{TimingTicket, WorkerOutcome};
use super::super::{CandidateRegistry, CaseRequest};
use super::{Call, Clock, Operand, byte_len, finish, invoke};
use super::{
    TimingScope, finish_call, fresh_graph, runtime, segmented_block, setup_hold, timed_block, work,
};
use crate::ValidationError;
use crate::worker::experiment_controls::request_scope;

#[derive(Clone, Copy)]
pub(super) struct OwnerJob<'a> {
    pub(super) registry: &'a CandidateRegistry,
    pub(super) request: &'a CaseRequest,
    pub(super) ticket: TimingTicket,
    pub(super) operands: &'a [Operand],
    pub(super) literal: Option<&'a crate::Fixture>,
}

pub(super) fn concurrent_owners(job: OwnerJob<'_>) -> Result<WorkerOutcome, ValidationError> {
    let owners = job.ticket.owners().max(1) as usize;
    let start = Barrier::new(owners);

    let blocks = std::thread::scope(|scope| {
        let joins: Vec<_> = (0..owners)
            .map(|_| {
                let start = &start;
                scope.spawn(move || owner_thread(job, start))
            })
            .collect();
        let mut blocks = Vec::with_capacity(owners);
        for join in joins {
            blocks.push(
                join.join()
                    .unwrap_or_else(|_| Err(ValidationError::setup("owner thread panicked"))),
            );
        }
        blocks
    });

    let mut owner_walls = Vec::with_capacity(owners);
    // Fence holds only when every owner fenced; any owner's fault taints the row.
    let mut fenced = FLAG_FENCE | crate::worker::wire::proof::RETIRED;
    let mut faults = 0u8;
    let mut first = None;
    let mut publications = super::proof::Capture::default();

    for block in blocks {
        let (block, captured) = block?;
        if publications.values.is_empty() {
            publications = captured;
        } else if publications.values != captured.values || publications.slots != captured.slots {
            return Err(ValidationError::setup(
                "proof owners captured different publications",
            ));
        }
        owner_walls.push(block.ns);
        fenced &= block.observed;
        faults |= block.observed & OBSERVED_FLAGS & !FLAG_FENCE;
        if first.is_none() {
            first = Some(block);
        }
    }

    let mut block = first.ok_or_else(|| ValidationError::setup("no owner block"))?;
    block.observed = fenced | faults;

    if Clock::for_request(job.request) == Clock::Disabled {
        return super::completed_outcome(
            job.request,
            (block, publications),
            vec![job.ticket.iterations(); owners],
        );
    }

    Ok(WorkerOutcome::Timed {
        facts: facts(job.ticket, &block),
        owner_walls,
        paths: std::mem::take(&mut block.paths.ids),
    })
}

fn owner_thread(
    job: OwnerJob<'_>,
    start: &Barrier,
) -> Result<(Block, super::proof::Capture), ValidationError> {
    let runtime = match runtime::runtime_for_request(job.request, (false, None, None)) {
        Ok(runtime) => runtime,
        Err(error) => {
            start.wait();
            return Err(error);
        }
    };

    let call = Call {
        registry: job.registry,
        request: job.request,
        runtime: &runtime,
        operands: job.operands,
        literal: job.literal,
    };

    runtime.enter(|| {
        if Clock::for_request(job.request) == Clock::Disabled {
            observed_block(call, job.ticket, Some(start))
        } else {
            owner_block(call, job.ticket, Some(start))
                .map(|block| (block, super::proof::Capture::default()))
        }
    })
}

pub(super) fn cold_blocks(
    registry: &CandidateRegistry,
    request: &CaseRequest,
    job: (TimingTicket, &[Operand], Option<&crate::Fixture>),
) -> Result<WorkerOutcome, ValidationError> {
    let (ticket, operands, literal) = job;

    let mut total = 0u64;
    let mut observed = super::BlockReceipt::new();
    let required = super::RequiredWork::for_scope(ticket.scope());
    let mut block = None;
    let mut publications = super::proof::Capture::default();
    let warmup = if Clock::for_request(request) == Clock::Disabled {
        u32::from(ticket.warmup())
    } else {
        0
    };

    for index in 0..=warmup + ticket.iterations() {
        let capture = index == warmup + ticket.iterations();
        let started = Clock::for_request(request).start();
        let runtime = runtime::runtime_for_request(request, (false, None, None))?;

        let call = Call {
            registry,
            request,
            runtime: &runtime,
            operands,
            literal,
        };

        let run = || {
            runtime.enter(|| {
                let (outputs, inputs, receipt) = if ticket.mutant() == super::TimingMutant::SkipWork
                {
                    (Vec::new(), Vec::new(), super::IterationReceipt::default())
                } else {
                    invoke(call, &[])?
                };

                let bytes = outputs.iter().map(byte_len).sum::<u64>();
                if capture && Clock::for_request(request) == Clock::Disabled {
                    publications.extend(super::proof::capture_values(&outputs, &inputs, &[])?);
                }

                let receipt = finish(
                    ticket.mutant(),
                    super::Iteration {
                        tensors: outputs,
                        receipt,
                    },
                )?;
                Ok::<_, ValidationError>((Clock::elapsed(started), bytes, receipt))
            })
        };

        let (elapsed, bytes, receipt) = if capture {
            runtime.with_dispatch_trace(64, || {
                request_scope(request, &runtime, || {
                    super::runtime::memory_scope(&runtime, run)
                })
            })
        } else {
            request_scope(request, &runtime, || {
                super::runtime::memory_scope(&runtime, run)
            })
        }?;

        if capture {
            block = Some((path_sum(&runtime), bytes));
        } else if index >= warmup {
            total = total.saturating_add(elapsed);
            observed.include(receipt, required);
        }
    }

    let (paths, output_bytes) =
        block.ok_or_else(|| ValidationError::setup("cold capture missing"))?;

    let block = Block {
        ns: total,
        paths,
        output_bytes,
        observed: if Clock::for_request(request) == Clock::Disabled {
            observed.proof_flags()
        } else {
            observed.flags()
        },
    };

    if Clock::for_request(request) == Clock::Disabled {
        return super::completed_outcome(request, (block, publications), vec![ticket.iterations()]);
    }

    Ok(WorkerOutcome::Timed {
        facts: facts(ticket, &block),
        owner_walls: Vec::new(),
        paths: block.paths.ids,
    })
}

/// Setup and warmup, optional start barrier, one timed block, then one untimed
/// capture iteration for selected paths and output bytes.
pub(super) fn owner_block(
    call: Call<'_>,
    ticket: TimingTicket,
    barrier: Option<&Barrier>,
) -> Result<Block, ValidationError> {
    request_scope(call.request, call.runtime, || {
        runtime::memory_scope(call.runtime, || {
            owner_block_inner(call, ticket, (barrier, None))
        })
    })
}

pub(super) fn observed_block(
    call: Call<'_>,
    ticket: TimingTicket,
    barrier: Option<&Barrier>,
) -> Result<(Block, super::proof::Capture), ValidationError> {
    let mut publications = super::proof::Capture::default();

    let block = request_scope(call.request, call.runtime, || {
        runtime::memory_scope(call.runtime, || {
            owner_block_inner(call, ticket, (barrier, Some(&mut publications)))
        })
    })?;
    Ok((block, publications))
}

fn owner_block_inner(
    call: Call<'_>,
    ticket: TimingTicket,
    (start, mut capture): (Option<&Barrier>, Option<&mut super::proof::Capture>),
) -> Result<Block, ValidationError> {
    let ready = setup_hold(call, ticket);
    if let Some(barrier) = start {
        barrier.wait();
    }

    let mut hold = ready?;

    let (ns, observed) = if ticket.scope() == TimingScope::BackwardOnly {
        segmented_block(call, ticket, &mut hold)?
    } else {
        timed_block(call, ticket, &mut hold)?
    };

    if super::stages::StageSet::is_envelope(call.request.fixture()) {
        hold.next_alternate = false;
    }

    let (paths, output_bytes) = call.runtime.with_dispatch_trace(64, || {
        call.runtime.clear_selected_paths();
        let fresh = fresh_graph(call, ticket.scope())?;

        let alternate = hold.next_alternate;
        let fenced = work(call, ticket, (&mut hold, fresh.as_ref()))?;
        let output_bytes = fenced
            .tensors
            .iter()
            .fold(0u64, |acc, tensor| acc.saturating_add(byte_len(tensor)));

        if let Some(capture) = capture.as_mut() {
            capture.extend(super::proof::capture_iteration(
                call,
                (&hold, fresh.as_ref()),
                (&fenced.tensors, alternate),
            )?);
        }

        finish_call(ticket, (&hold, fenced))?;

        if hold.alternate.is_some() {
            // Capture both configurations after the clock. A changing-shape row
            // cannot borrow one variant's selected path as proof for the other.
            let alternate = hold.next_alternate;

            let second = work(call, ticket, (&mut hold, None))?;
            if let Some(capture) = capture.as_mut() {
                capture.extend(super::proof::capture_iteration(
                    call,
                    (&hold, None),
                    (&second.tensors, alternate),
                )?);
            }
            finish_call(ticket, (&hold, second))?;
        }

        let mut paths = path_sum(call.runtime);
        if hold.alternate.is_some() {
            // The two untimed captures identify both selected paths. Traffic and
            // FLOPs describe one mean invocation, matching the timed per-call wall.
            paths.flops /= 2;
            paths.logical_bytes /= 2;
            paths.issued_bytes /= 2;
            paths.cache_bytes /= 2;
        }

        Ok::<_, ValidationError>((paths, output_bytes))
    })?;
    Ok(Block {
        ns,
        paths,
        output_bytes,
        observed,
    })
}
