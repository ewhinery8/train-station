//! Observe actual lifecycle publications independently of elapsed timing facts.

use train_station::Tensor;

use crate::ValidationError;
use crate::worker::timed_paths::{Block, granted_workers};
use crate::worker::{CaseRequest, EncodedTensor, PublicationRole, PublicationSlot, WorkerOutcome};

#[derive(Default)]
pub(super) struct Capture {
    pub(super) values: Vec<EncodedTensor>,
    pub(super) slots: Vec<PublicationSlot>,
}

impl Capture {
    pub(super) fn extend(&mut self, mut other: Self) {
        let offset = self.values.len() as u32;
        let stage = self.slots.last().map_or(0, |slot| slot.stage() + 1);
        for slot in &mut other.slots {
            *slot = PublicationSlot::new(
                (slot.stage() + stage, slot.role(), slot.ordinal()),
                (
                    slot.dtype(),
                    slot.shape().to_vec(),
                    slot.device().to_string(),
                ),
                slot.payload().map(|index| index + offset),
            );
        }
        self.values.extend(other.values);
        self.slots.extend(other.slots);
    }
}

pub(super) fn completed_outcome(
    request: &CaseRequest,
    (block, capture): (Block, Capture),
    owner_calls: Vec<u32>,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::setup("proof requires lifecycle ticket"))?;

    let effective = if super::stages::StageSet::is_envelope(request.fixture())
        && super::stages::permission_from_header(request.fixture())?
            == train_station::runtime::CpuThreading::CallerOnly
    {
        1
    } else {
        granted_workers(ticket.workers())
    };

    // These request selectors construct CUDA ordinal zero. Core device names are
    // backend names; the protocol's placement string also carries the ordinal.
    let slots = if crate::developer::cuda::is_device(request) {
        capture
            .slots
            .into_iter()
            .map(|slot| {
                let device = if slot.device() == "cuda" {
                    "cuda:0"
                } else {
                    slot.device()
                };
                PublicationSlot::new(
                    (slot.stage(), slot.role(), slot.ordinal()),
                    (slot.dtype(), slot.shape().to_vec(), device.to_string()),
                    slot.payload(),
                )
            })
            .collect()
    } else {
        capture.slots
    };

    let facts = crate::worker::CompletedFacts::new(ticket, owner_calls, block.output_bytes)
        .with_observations((effective, block.paths.admitted), block.observed)
        .with_slots(slots);

    facts.verify(ticket)?;
    facts.verify_publications(&capture.values)?;

    if super::stages::StageSet::is_envelope(request.fixture()) {
        super::stages::StageSet::decode(request.fixture(), ticket, super::stages::LIMITS)?
            .validate_capture(facts.slots())?;
    }

    Ok(WorkerOutcome::Completed {
        facts,
        publications: capture.values,
        paths: block.paths.ids,
    })
}

pub(super) fn capture_publications(tensors: &[Tensor]) -> Result<Capture, ValidationError> {
    let WorkerOutcome::Outputs(encoded) = crate::worker::process::encode_outputs(tensors)? else {
        unreachable!("tensor encoder returns outputs")
    };

    let slots = tensors
        .iter()
        .enumerate()
        .map(|(ordinal, tensor)| {
            PublicationSlot::tensor(
                (0, PublicationRole::Output, ordinal as u32),
                tensor,
                Some(ordinal as u32),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(Capture {
        values: encoded,
        slots,
    })
}

pub(super) fn gradients(inputs: &[Tensor], leaves: &[Option<Tensor>]) -> Vec<Tensor> {
    if leaves.is_empty() {
        return super::grads_of(inputs);
    }

    leaves
        .iter()
        .filter_map(|leaf| leaf.as_ref().and_then(Tensor::grad))
        .collect()
}

pub(super) fn capture_values(
    outputs: &[Tensor],
    inputs: &[Tensor],
    leaves: &[Option<Tensor>],
) -> Result<Capture, ValidationError> {
    let mut capture = capture_publications(outputs)?;

    for (ordinal, input) in inputs.iter().enumerate() {
        let leaf = if leaves.is_empty() {
            Some(input)
        } else {
            leaves[ordinal].as_ref()
        };
        let gradient = leaf.and_then(Tensor::grad);
        let metadata = gradient.as_ref().or(leaf).unwrap_or(input);
        let payload = gradient.as_ref().map(|_| capture.values.len() as u32);
        capture.slots.push(PublicationSlot::tensor(
            (0, PublicationRole::InputGradient, ordinal as u32),
            metadata,
            payload,
        )?);
        if let Some(gradient) = gradient {
            capture
                .values
                .extend(capture_publications(&[gradient])?.values);
        }
    }

    Ok(capture)
}

pub(super) fn capture_iteration(
    call: super::Call<'_>,
    (hold, graph): (&super::Hold, Option<&super::Graph>),
    (tensors, alternate): (&[Tensor], bool),
) -> Result<Capture, ValidationError> {
    let ticket = call.request.timing().expect("captured lifecycle ticket");

    if let Some(graph) = graph.or(hold.retained.as_ref()) {
        return capture_values(
            std::slice::from_ref(&graph.output),
            &graph.inputs,
            &graph.leaves,
        );
    }

    let inputs = if alternate {
        hold.alternate.as_deref().unwrap_or(&hold.prepared)
    } else {
        &hold.prepared
    };

    let gradients = if ticket.scope() == crate::worker::TimingScope::ForwardBackward {
        gradients(inputs, &hold.leaves).len()
    } else {
        0
    };

    capture_values(&tensors[..tensors.len() - gradients], inputs, &hold.leaves)
}
