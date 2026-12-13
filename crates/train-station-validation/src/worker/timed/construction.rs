//! Owning import from preloaded host values without an intermediate core allocation.

use train_station::{Tensor, TensorBuilder};

use super::clock::Clock;
use super::stages::{Stage, StageSet};
use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};
use crate::worker::{
    CaseRequest, PublicationRole, PublicationSlot, TimingMutant, TimingPattern, TimingScope,
    WorkerOutcome,
};

struct Source {
    values: Vec<f32>,
    builder: bool,
}

impl Source {
    fn new(stage: &Stage) -> Result<Self, ValidationError> {
        let words = GraphWords::decode(stage.attributes())?;

        if words.len() != 4
            || words.get(0)? != 27
            || words.get(1)? != 1
            || !matches!(words.get(2)?, 0 | 4)
        {
            return Err(invalid(
                "owning import requires opcode27, revision1 and mode0 or mode4",
            ));
        }

        let count = words.get(3)? as usize;

        if !matches!(count, 0 | 1 | 16 | 8192 | 9_625_000 | 38_500_000) {
            return Err(invalid(
                "owning construction count is outside the frozen controls",
            ));
        }

        let [tensor] = stage.inputs().tensors() else {
            return Err(invalid("owning import requires one immutable source"));
        };

        let base = stage
            .inputs()
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .expect("validated fixture base");

        if base.dtype() != "f32"
            || base.device() != "cpu"
            || tensor.shape() != [count]
            || tensor.byte_strides() != [4]
            || tensor.leaf_id().is_some()
            || stage.inputs().output_ordinals() != [0]
        {
            return Err(invalid(
                "owning import requires the packed untracked CPU F32 source count",
            ));
        }

        let begin = tensor.byte_offset();
        let bytes = base
            .bytes()
            .get(begin..)
            .and_then(|tail| tail.get(..count * 4))
            .ok_or_else(|| invalid("owning import source exceeds immutable bytes"))?;

        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();

        Ok(Self {
            values,
            builder: words.get(2)? == 4,
        })
    }

    fn copy(&self) -> Result<Tensor, ValidationError> {
        if !self.builder {
            return Tensor::from_slice(&self.values).map_err(operation_error);
        }

        let runtime = train_station::default_runtime().map_err(operation_error)?;
        let mut builder = TensorBuilder::<f32>::try_new(&runtime, &[self.values.len()])
            .map_err(operation_error)?;
        builder.extend(&self.values).map_err(operation_error)?;
        builder.finish().map_err(operation_error)
    }
}

pub(super) fn handles(request: &CaseRequest) -> bool {
    request.operation_name() == "graph_probe"
        && request.attributes().get(..4) == Some(27u32.to_le_bytes().as_slice())
        && request.attributes().get(4..8) == Some(1u32.to_le_bytes().as_slice())
        && matches!(request.attributes().get(8..12), Some(mode) if mode == 0u32.to_le_bytes() || mode == 4u32.to_le_bytes())
}

pub(super) fn run(
    request: &CaseRequest,
    stages: &StageSet,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("owning import lifecycle ticket");

    if stages.stages().len() != 1
        || !matches!(
            ticket.scope(),
            TimingScope::ForwardWarm | TimingScope::ForwardCold
        )
        || ticket.pattern() != TimingPattern::Repeated
        || ticket.tracking() != 0
        || ticket.owners() > 1
        || ticket.mutant() != TimingMutant::None
        || request.seed().is_some()
        || request.force_path().is_some()
        || stages.stages()[0].seed().is_some()
    {
        return Err(invalid(
            "owning import requires one repeated forward stage without gradients, fanout or planted faults",
        ));
    }

    let stage = &stages.stages()[0];
    let cold = ticket.scope() == TimingScope::ForwardCold;
    let clock = Clock::for_request(request);
    let retained = if cold {
        None
    } else {
        Some((
            super::runtime::runtime_for_request(request, (false, None, None))?,
            Source::new(stage)?,
        ))
    };

    let mut elapsed = 0u64;
    let mut observed = super::BlockReceipt::new();
    let required = super::RequiredWork::for_scope(ticket.scope());
    let mut captured = super::proof::Capture::default();
    let mut paths = None;
    let mut output_bytes = 0;

    for index in 0..u32::from(ticket.warmup()) + ticket.iterations() {
        let measured = index >= u32::from(ticket.warmup());
        let cold_start = if cold && measured {
            clock.start()
        } else {
            None
        };

        let fresh = if cold {
            Some((
                super::runtime::runtime_for_request(request, (false, None, None))?,
                Source::new(stage)?,
            ))
        } else {
            None
        };

        let (runtime, source) = fresh
            .as_ref()
            .or(retained.as_ref())
            .expect("owning import invocation owner");

        let started = if !cold && measured {
            clock.start()
        } else {
            None
        };

        let (receipt, capture) =
            runtime.enter(|| invoke(source, (cold, measured && clock == Clock::Disabled)))?;
        let invoke_elapsed = Clock::elapsed(started);
        paths = Some(crate::worker::timed_paths::path_sum(runtime));
        output_bytes = (source.values.len() * 4) as u64;
        drop(fresh);

        if measured {
            elapsed = elapsed.saturating_add(if cold {
                Clock::elapsed(cold_start)
            } else {
                invoke_elapsed
            });
            observed.include(receipt, required);
            if let Some(capture) = capture {
                captured = capture;
            }
        }
    }

    drop(retained);
    let block = crate::worker::timed_paths::Block {
        ns: elapsed,
        paths: paths.expect("positive owning import iterations"),
        output_bytes,
        observed: if clock == Clock::Disabled {
            observed.proof_flags()
        } else {
            observed.flags()
        },
    };

    if clock == Clock::Disabled {
        super::completed_outcome(request, (block, captured), vec![ticket.iterations()])
    } else {
        Ok(WorkerOutcome::Timed {
            facts: crate::worker::timed_paths::facts(ticket, &block),
            owner_walls: Vec::new(),
            paths: block.paths.ids,
        })
    }
}

fn invoke(
    source: &Source,
    (cold, capture): (bool, bool),
) -> Result<(super::IterationReceipt, Option<super::proof::Capture>), ValidationError> {
    let output = source.copy()?;

    // A timed invocation never constructs publication metadata or host observations.
    let captured = if capture {
        let mut captured = super::proof::capture_publications(std::slice::from_ref(&output))?;
        captured.slots.push(PublicationSlot::new(
            (0, PublicationRole::InputGradient, 0),
            (1, vec![source.values.len() as u64], "cpu".to_string()),
            None,
        ));
        Some(captured)
    } else {
        None
    };

    let receipt = super::finish(
        TimingMutant::None,
        super::Iteration::new(vec![output], super::IterationReceipt::forward(cold)),
    )?;

    Ok((receipt, captured))
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) fn smoke_request(mode: u32, count: usize, scope: TimingScope) -> CaseRequest {
    use crate::worker::{ProtocolLimits, RunKind, TimingTicket};
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};
    use train_station::runtime::CpuThreading;

    let inputs = if matches!(mode, 0 | 4) {
        Fixture::new(
            vec![StorageBase::new(
                "source",
                vec![count],
                (0..count)
                    .flat_map(|index| ((index as f32 - 3.0) / 8.0).to_le_bytes())
                    .collect(),
            )],
            vec![FixtureTensor::new(
                "source",
                TensorLayout {
                    shape: vec![count],
                    byte_strides: vec![4],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "source".into(),
                    leaf_id: None,
                    view_recipe: ViewRecipe::Identity,
                },
            )],
        )
    } else {
        Fixture::new(vec![], vec![])
    };

    let attributes = [27, 1, mode, count as u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();

    let stages = StageSet::new(
        CpuThreading::CallerOnly,
        vec![Stage::new(attributes.clone(), inputs, None)],
    );

    let ticket = TimingTicket::new(scope, 1, 1).with_tracking(0);

    CaseRequest::new(
        format!(
            "trial-ingest-fill-mode{mode}-n{count}-{}-smoke",
            scope.as_str()
        ),
        ("graph_probe", "1.0.0"),
        (
            attributes,
            stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
        ),
    )
    .with_timing(ticket)
    .with_run_kind(RunKind::DispatchProof)
}
