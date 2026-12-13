//! Mutable workloads reset before warm compute and publish after completed work.

use std::io::Write;

use train_station::{Runtime, Tensor};

use super::clock::Clock;
use super::stages::{Stage, StageSet};
use crate::ValidationError;
use crate::contract::GraphWords;
use crate::worker::experiment_controls::{Control, admits_reference_force, request_scope};
use crate::worker::{CaseRequest, TimingMutant, TimingScope, WorkerOutcome};

enum Prepared {
    AdamW(Box<crate::developer::optimizer::frozen_adamw::Prepared>),
    Mlp(Box<crate::ml_workload::PreparedMlp>),
    Workload(Box<crate::ml_workload::PreparedWorkload>),
    Practical(Box<crate::contract::PreparedPractical>),
    Functional(Box<crate::contract::PreparedFunctional>),
}

#[cfg(test)]
mod tests;

impl Prepared {
    fn new(runtime: &Runtime, stage: &Stage) -> Result<Self, ValidationError> {
        let inputs = stage.inputs().import_with(super::stages::LIMITS)?;
        let words = GraphWords::decode(stage.attributes())?;

        match words.get(0)? {
            26 => {
                crate::developer::optimizer::frozen_adamw::Prepared::new(runtime, &inputs, &words)
                    .map(|value| Self::AdamW(Box::new(value)))
            }
            19 if matches!(words.get(2)?, 1 | 14) => {
                crate::ml_workload::PreparedMlp::new(&inputs, &words)
                    .map(|value| Self::Mlp(Box::new(value)))
            }
            19 => crate::ml_workload::PreparedWorkload::new(&inputs, &words)
                .map(|value| Self::Workload(Box::new(value))),
            32 | 33 => crate::contract::PreparedPractical::new(&inputs, &words)
                .map(|value| Self::Practical(Box::new(value))),
            36 => crate::contract::PreparedFunctional::new(&inputs, &words)
                .map(|value| Self::Functional(Box::new(value))),
            _ => unreachable!("stateful opcode selected"),
        }
    }

    fn reset(&mut self) -> Result<(), ValidationError> {
        match self {
            Self::AdamW(value) => value.reset(),
            Self::Mlp(value) => value.reset(),
            Self::Workload(value) => value.reset(),
            Self::Practical(value) => value.reset(),
            Self::Functional(value) => {
                value.reset();
                Ok(())
            }
        }
    }

    fn invoke(&mut self, runtime: &Runtime, capture: bool) -> Result<(), ValidationError> {
        match self {
            Self::AdamW(value) => value.invoke(runtime, capture),
            Self::Mlp(value) => value.invoke(capture),
            Self::Workload(value) => value.invoke(capture),
            Self::Practical(value) => value.invoke(capture),
            Self::Functional(value) => value.invoke(capture),
        }
    }

    fn publications(&mut self) -> Vec<Tensor> {
        match self {
            Self::AdamW(value) => value.publications(),
            Self::Mlp(value) => value.publications(),
            Self::Workload(value) => value.publications(),
            Self::Practical(value) => value.publications(),
            Self::Functional(value) => value.publications(),
        }
    }

    fn observe(&self) -> Result<Tensor, ValidationError> {
        match self {
            Self::AdamW(value) => value.observe(),
            Self::Mlp(value) => value.observe(),
            Self::Workload(value) => value.observe(),
            Self::Practical(value) => value.observe(),
            Self::Functional(value) => value.observe(),
        }
    }
}

/// Upgrade a literal warm workload request to the same prepared invocation owner.
pub(crate) fn prepared_literal(
    request: &CaseRequest,
) -> Result<Option<CaseRequest>, ValidationError> {
    if request.operation_name() != "graph_probe"
        || request.attributes().get(..4) != Some(19u32.to_le_bytes().as_slice())
        || StageSet::is_envelope(request.fixture())
        || request
            .timing()
            .is_none_or(|ticket| ticket.mutant() != TimingMutant::None)
    {
        return Ok(None);
    }

    let ticket = request.timing().expect("literal lifecycle");
    let Some(fixture) = super::inputs::literal_workload_fixture(request, ticket)? else {
        return Ok(None);
    };

    let stages = StageSet::new(
        train_station::runtime::CpuThreading::HelpersAllowed,
        vec![Stage::new(request.attributes().to_vec(), fixture, None)],
    );

    let prepared = CaseRequest::new(
        request.case_id(),
        (request.operation_name(), request.semantic_version()),
        (
            request.attributes().to_vec(),
            stages.encode(ticket, super::stages::LIMITS)?,
        ),
    )
    .with_run_kind(request.run_kind())
    .with_timing(ticket);
    stages.validate_request(&prepared)?;

    Ok(Some(prepared))
}

pub(crate) fn is_prepared_stateful(request: &CaseRequest) -> bool {
    request.operation_name() == "graph_probe"
        && request.attributes().get(..4).is_some_and(|bytes| {
            matches!(
                u32::from_le_bytes(bytes.try_into().expect("opcode width")),
                19 | 26 | 32 | 33 | 36
            )
        })
}

pub(super) fn run(
    request: &CaseRequest,
    stages: &StageSet,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("stateful lifecycle ticket");
    if !matches!(
        ticket.scope(),
        TimingScope::ForwardWarm | TimingScope::ForwardCold
    ) || ticket.mutant() != TimingMutant::None
        || ticket.owners() > 1
        || ticket.tracking() != 0
        || ticket.pattern() != crate::worker::TimingPattern::Repeated
        || !admits_reference_force(request)?
        || request.seed().is_some()
        || stages.stages().iter().any(|stage| stage.seed().is_some())
    {
        return Err(ValidationError::setup(
            "stateful invocation requires forward lifecycle, one owner, no outer gradient and no planted fault",
        ));
    }

    let clock = Clock::for_request(request);
    let cold = ticket.scope() == TimingScope::ForwardCold;

    let mut retained_runtime = Some(super::runtime::runtime_for_request(
        request,
        (false, None, None),
    )?);
    let runtime = retained_runtime.as_ref().expect("created runtime");

    let mut prepared = request_scope(request, runtime, || {
        runtime.enter(|| {
            stages
                .stages()
                .iter()
                .map(|stage| Prepared::new(runtime, stage))
                .collect::<Result<Vec<_>, _>>()
        })
    })?;

    let bytes = request_scope(request, runtime, || {
        runtime.enter(|| {
            let mut bytes = Vec::new();
            for owner in &mut prepared {
                let mut capture = || {
                    owner.invoke(runtime, true)?;
                    bytes.push(super::byte_len(&owner.observe()?));
                    owner.reset()
                };
                if matches!(
                    Control::parse(request.force_path())?,
                    Some(Control::Tuning(_))
                ) {
                    runtime.with_tuning_fixture_capture(capture)?;
                } else {
                    capture()?;
                }
            }
            Ok::<_, ValidationError>(bytes)
        })
    })?;

    if cold {
        request_scope(request, runtime, || {
            drop(std::mem::take(&mut prepared));
            Ok(())
        })?;
        drop(retained_runtime.take());
    }

    let mut elapsed = 0u64;
    let mut captured: Vec<Option<super::proof::Capture>> =
        (0..stages.stages().len()).map(|_| None).collect();
    let mut observed = super::BlockReceipt::new();
    let required = super::RequiredWork::for_scope(ticket.scope());
    let mut paths = None;

    for index in 0..u32::from(ticket.warmup()) + ticket.iterations() {
        let ordinal = index as usize % stages.stages().len();
        let measured = index >= u32::from(ticket.warmup());
        let capture = measured && clock == Clock::Disabled;

        let cold_start = if cold && measured {
            clock.start()
        } else {
            None
        };

        let fresh_runtime = if cold {
            Some(super::runtime::runtime_for_request(
                request,
                (false, None, None),
            )?)
        } else {
            None
        };

        let runtime = fresh_runtime
            .as_ref()
            .or(retained_runtime.as_ref())
            .expect("invocation runtime");

        let (receipt, values, invocation_elapsed) = request_scope(request, runtime, || {
            runtime.enter(|| {
                let mut fresh = if cold {
                    Some(Prepared::new(runtime, &stages.stages()[ordinal])?)
                } else {
                    None
                };

                let owner = if let Some(owner) = fresh.as_mut() {
                    owner
                } else {
                    &mut prepared[ordinal]
                };

                if !cold {
                    owner.reset()?;
                }

                let started = if !cold && measured {
                    clock.start()
                } else {
                    None
                };

                owner.invoke(runtime, capture)?;
                let tensors = owner.publications();
                let receipt = super::finish(
                    TimingMutant::None,
                    super::Iteration::new(tensors, super::IterationReceipt::forward(cold)),
                )?;
                let invocation_elapsed = Clock::elapsed(started);

                let values = if capture {
                    let output = owner.observe()?;
                    let inputs = stages.stages()[ordinal]
                        .inputs()
                        .import_with(super::stages::LIMITS)?;
                    Some(super::proof::capture_values(&[output], &inputs, &[])?)
                } else {
                    None
                };

                drop(fresh);
                Ok::<_, ValidationError>((receipt, values, invocation_elapsed))
            })
        })?;

        paths = Some(crate::worker::timed_paths::path_sum(runtime));
        drop(fresh_runtime);

        if measured {
            observed.include(receipt, required);
            elapsed = elapsed.saturating_add(if cold {
                Clock::elapsed(cold_start)
            } else {
                invocation_elapsed
            });
            if let Some(values) = values {
                captured[ordinal] = Some(values);
            }
        }
    }

    if let Some(runtime) = &retained_runtime {
        if Control::parse(request.force_path())? == Some(Control::Tuning(true)) {
            writeln!(
                std::io::stderr().lock(),
                "TUNING origin=synthetic-analytical fixture_hits={}",
                runtime.tuning_fixture_hits()
            )
            .map_err(|error| ValidationError::process(error.to_string()))?;
        }
        request_scope(request, runtime, || {
            drop(prepared);
            Ok(())
        })?;
    }

    drop(retained_runtime);

    let block = crate::worker::timed_paths::Block {
        ns: elapsed,
        paths: paths.expect("positive iteration count"),
        output_bytes: bytes[0],
        observed: if clock == Clock::Disabled {
            observed.proof_flags()
        } else {
            observed.flags()
        },
    };

    if clock == Clock::Disabled {
        let mut capture = super::proof::Capture::default();
        for stage in captured {
            capture.extend(stage.ok_or_else(|| {
                ValidationError::setup("stateful lifecycle omitted immutable stage")
            })?);
        }
        super::completed_outcome(request, (block, capture), vec![ticket.iterations()])
    } else {
        Ok(WorkerOutcome::Timed {
            facts: crate::worker::timed_paths::facts(ticket, &block),
            owner_walls: Vec::new(),
            paths: block.paths.ids,
        })
    }
}
