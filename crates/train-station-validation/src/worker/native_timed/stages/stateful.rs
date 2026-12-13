//! Prepared state resets outside warm compute; host packet export follows completion.

use train_station::runtime::CpuThreading;

use super::{Clock, Prepared, RunDescriptor, StageSet, capture};
use crate::ValidationError;
use crate::worker::{CaseRequest, TimingScope, WorkerOutcome};

pub(super) fn run(
    request: &CaseRequest,
    stages: &StageSet,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("stateful lifecycle ticket");

    if !matches!(
        ticket.scope(),
        TimingScope::ForwardWarm | TimingScope::ForwardCold
    ) || ticket.tracking() != 0
        || ticket.pattern() != crate::worker::TimingPattern::Repeated
        || ticket.owners() > 1
        || ticket.mutant() != crate::worker::TimingMutant::None
        || !crate::worker::experiment_controls::admits_reference_force(request)?
        || request.seed().is_some()
        || stages.stages().iter().any(|stage| stage.seed().is_some())
    {
        return Err(ValidationError::setup(
            "stateful workload requires forward lifecycle without outer cotangent",
        ));
    }

    let workers = if stages.helper_permission() == CpuThreading::CallerOnly {
        1
    } else {
        crate::worker::granted_workers(ticket.workers())
    };

    let clock = Clock::for_request(request);
    let cold = ticket.scope() == TimingScope::ForwardCold;
    let mut prepared = Vec::new();
    let mut captures = capture::Captures::new(stages.stages().len());
    let mut stage_bytes = Vec::new();
    for (ordinal, stage) in stages.stages().iter().enumerate() {
        let owner = Prepared::new(request, stage, workers)?;
        drop(owner.case.run(&RunDescriptor::stateful_reset())?);
        drop(owner.case.run(&RunDescriptor::stateful_invoke(true))?);
        let result = owner.case.run(&RunDescriptor::stateful_observe())?;
        stage_bytes.push(captures.observe((&result, false), (ordinal, stage, request))?);
        prepared.push(owner);
    }

    if cold {
        prepared.clear();
    }

    let mut elapsed = 0u64;
    for index in 0..u32::from(ticket.warmup()) + ticket.iterations() {
        let ordinal = index as usize % stages.stages().len();
        let measured = index >= u32::from(ticket.warmup());

        let started = if cold && measured {
            clock.start()
        } else {
            None
        };

        let fresh = if cold {
            Some(Prepared::new(request, &stages.stages()[ordinal], workers)?)
        } else {
            None
        };
        let owner = fresh.as_ref().unwrap_or_else(|| &prepared[ordinal]);
        drop(owner.case.run(&RunDescriptor::stateful_reset())?);

        let invoke_start = if !cold && measured {
            clock.start()
        } else {
            None
        };

        let observe = measured && clock == Clock::Disabled;
        drop(owner.case.run(&RunDescriptor::stateful_invoke(observe))?);
        let invocation_elapsed = Clock::elapsed(invoke_start);

        if observe {
            let result = owner.case.run(&RunDescriptor::stateful_observe())?;
            captures.observe(
                (&result, true),
                (ordinal, &stages.stages()[ordinal], request),
            )?;
        }

        drop(fresh);
        if measured {
            elapsed = elapsed.saturating_add(if cold {
                Clock::elapsed(started)
            } else {
                invocation_elapsed
            });
        }
    }

    drop(prepared);

    let input_bytes = stages
        .stages()
        .iter()
        .flat_map(|stage| stage.inputs().bases())
        .map(|base| base.bytes().len() as u64)
        .sum();

    captures.outcome(
        (request, stages),
        ((elapsed, stage_bytes[0]), (workers, input_bytes)),
    )
}

#[cfg(test)]
mod tests;
