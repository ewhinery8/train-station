//! One shared immutable-stage invocation owner for clocked work and clock-disabled proof.

use std::mem::size_of;

use train_station::runtime::CpuThreading;

use super::{Clock, RunDescriptor};
use crate::ValidationError;
use crate::worker::ffi::{ABI_VERSION, CaseDescriptor, NativeCase, NativeContext};
use crate::worker::native::{OwnedInputs, owned_inputs};
use crate::worker::timed::stages::{Stage, StageSet};
use crate::worker::{CaseRequest, RecipeId, TimingScope, WorkerOutcome};

pub(super) mod capture;
mod stateful;

/// Drop cases before contexts and the descriptor backing, including the final invocation.
struct Prepared {
    case: NativeCase,
    _context: NativeContext,
    _inputs: OwnedInputs,
    seed: Option<OwnedInputs>,
}

impl Prepared {
    fn new(request: &CaseRequest, stage: &Stage, workers: u32) -> Result<Self, ValidationError> {
        let inputs = owned_inputs(stage.inputs())?;
        let context = NativeContext::create(&crate::worker::native_device::configuration(
            request,
            Some(workers),
        ))?;
        let recipe = RecipeId::from_contract(request.operation_name(), request.semantic_version())
            .ok_or_else(|| ValidationError::setup("staged native operation has no recipe"))?;
        let attributes =
            crate::worker::native::copy_attributes(request.operation_name(), stage.attributes());

        let case = context.prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: recipe.as_u32(),
            input_count: inputs.descriptors.len() as u32,
            inputs: inputs.descriptors.as_ptr(),
            attributes: attributes.as_ptr(),
            attributes_bytes: attributes.len() as u64,
        })?;

        if request.timing().is_some_and(|ticket| {
            matches!(
                ticket.scope(),
                TimingScope::ForwardWarm | TimingScope::ForwardCold
            ) && ticket.tracking() != 0
        }) {
            drop(case.run(&RunDescriptor::prepare_forward_tracked())?);
        }

        let seed = stage.seed().map(owned_inputs).transpose()?;

        Ok(Self {
            case,
            _context: context,
            _inputs: inputs,
            seed,
        })
    }

    fn prepare(&self, descriptor: RunDescriptor) -> Result<(), ValidationError> {
        let seed = self.seed.as_ref().ok_or_else(|| {
            ValidationError::setup("staged backward requires explicit shared cotangent")
        })?;
        drop(
            self.case
                .run(&descriptor.seeded(seed.descriptors.as_ptr()))?,
        );
        Ok(())
    }
}

pub(super) fn run(request: &CaseRequest) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("staged lifecycle ticket");
    let stages = StageSet::decode(request.fixture(), ticket, crate::worker::stages::LIMITS)?;
    stages.validate_request(request)?;

    if ticket.scope() == TimingScope::ProcessCold
        || ticket.mutant() != crate::worker::TimingMutant::None
    {
        return Err(ValidationError::setup(
            "staged native scope or planted fault has no invocation owner",
        ));
    }

    if crate::worker::timed::is_prepared_stateful(request) {
        return stateful::run(request, &stages);
    }

    let workers = if stages.helper_permission() == CpuThreading::CallerOnly {
        1
    } else {
        crate::worker::timed_paths::granted_workers(ticket.workers())
    };

    let clock = Clock::for_request(request);
    let cold = ticket.scope() == TimingScope::ForwardCold;
    let mut prepared = Vec::new();
    if !cold {
        for stage in stages.stages() {
            let value = Prepared::new(request, stage, workers)?;
            match ticket.scope() {
                TimingScope::ForwardBackward => value.prepare(RunDescriptor::prepare_tracked())?,
                TimingScope::RetainedBackward => value.prepare(RunDescriptor::retained_prepare())?,
                _ => {}
            }
            prepared.push(value);
        }
    }

    let mut captures = capture::Captures::new(stages.stages().len());
    let mut stage_bytes = Vec::new();
    for (ordinal, stage) in stages.stages().iter().enumerate() {
        let fresh = if cold {
            Some(Prepared::new(request, stage, workers)?)
        } else {
            None
        };
        let value = fresh.as_ref().unwrap_or_else(|| &prepared[ordinal]);

        // Domain validation and publication census stay outside both invocation clocks.
        drop(value.case.run(&RunDescriptor::forward())?);

        if ticket.scope() == TimingScope::BackwardOnly {
            value.prepare(RunDescriptor::backward_prepare())?;
        }

        let descriptor = invocation(ticket.scope()).completed(false);
        let probe = value.case.run(&descriptor)?;
        stage_bytes.push(captures.observe((&probe, false), (ordinal, stage, request))?);
    }

    let retain_snapshot = request.operation_name() == "copy" && !cold;
    let mut previous = None;
    let mut elapsed = 0u64;
    let mut output_bytes = 0u64;
    for index in 0..u32::from(ticket.warmup()) + ticket.iterations() {
        let ordinal = index as usize % stages.stages().len();
        let stage = &stages.stages()[ordinal];
        let measured = index >= u32::from(ticket.warmup());

        let started = if cold && measured {
            clock.start()
        } else {
            None
        };

        let fresh = if cold {
            Some(Prepared::new(request, stage, workers)?)
        } else {
            None
        };
        let value = fresh.as_ref().unwrap_or_else(|| &prepared[ordinal]);

        if ticket.scope() == TimingScope::BackwardOnly {
            value.prepare(RunDescriptor::backward_prepare())?;
        }

        let descriptor = invocation(ticket.scope());
        let capture = clock == Clock::Disabled && measured;
        let invoke_start = if !cold && measured {
            clock.start()
        } else {
            None
        };

        let result = value.case.run(&descriptor.completed(capture))?;

        if measured {
            let observed = if capture {
                captures.observe((&result, true), (ordinal, stage, request))?
            } else {
                stage_bytes[ordinal]
            };
            if ordinal == 0 {
                output_bytes = observed;
            }
        }

        if retain_snapshot {
            drop(previous.replace(result));
            if index + 1 == u32::from(ticket.warmup()) + ticket.iterations() {
                drop(previous.take());
            }
        } else {
            drop(result);
        }

        drop(fresh);
        elapsed = elapsed.saturating_add(Clock::elapsed(if cold { started } else { invoke_start }));
    }

    drop(prepared);

    let input_bytes = stages
        .stages()
        .iter()
        .flat_map(|stage| stage.inputs().bases())
        .map(|base| base.bytes().len() as u64)
        .sum();

    captures.outcome(
        (request, &stages),
        ((elapsed, output_bytes), (workers, input_bytes)),
    )
}

fn invocation(scope: TimingScope) -> RunDescriptor {
    match scope {
        TimingScope::ForwardWarm | TimingScope::ForwardCold => RunDescriptor::forward_timed(),
        TimingScope::ForwardBackward => RunDescriptor::forward_backward_timed(),
        TimingScope::BackwardOnly => RunDescriptor::backward_timed(),
        TimingScope::RetainedBackward => RunDescriptor::retained_timed(),
        TimingScope::ProcessCold => unreachable!("rejected process-owned scope"),
    }
}

#[cfg(test)]
mod tests;
