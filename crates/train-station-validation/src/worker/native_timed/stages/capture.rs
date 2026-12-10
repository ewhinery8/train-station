//! Typed, input-ordered exports of the real completed native invocation.

use crate::ValidationError;
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{ExportQuery, NativeResult, PART_METADATA, PART_VALUES};
use crate::worker::timed::stages::{Stage, StageSet};
use crate::worker::{CaseRequest, EncodedTensor, TimingScope, WorkerOutcome};
use crate::worker::{PublicationRole, PublicationSlot};

pub(in crate::worker::native_timed) struct Captures {
    stages: Vec<(Vec<PublicationSlot>, Vec<EncodedTensor>)>,
}

impl Captures {
    pub(in crate::worker::native_timed) fn new(count: usize) -> Self {
        Self {
            stages: vec![(Vec::new(), Vec::new()); count],
        }
    }

    pub(in crate::worker::native_timed) fn observe(
        &mut self,
        (result, capture): (&NativeResult, bool),
        (ordinal, stage, request): (usize, &Stage, &CaseRequest),
    ) -> Result<u64, ValidationError> {
        let backward = matches!(
            request.timing().expect("ticket").scope(),
            TimingScope::ForwardBackward
                | TimingScope::BackwardOnly
                | TimingScope::RetainedBackward
        );

        let outputs = if backward {
            1
        } else {
            crate::worker::RecipeId::from_contract(
                request.operation_name(),
                request.semantic_version(),
            )
            .expect("prepared recipe")
            .output_count()
        };

        let mut slots = Vec::new();
        let mut values = Vec::new();
        let mut bytes = 0u64;
        for index in 0..outputs + stage.inputs().tensors().len() {
            let meta = result.export(ExportQuery {
                ordinal: index as u32,
                part: PART_METADATA,
            })?;

            let dtype = meta
                .get(..4)
                .ok_or_else(|| ValidationError::process("truncated native capture dtype"))?;
            let code = u32::from_le_bytes(dtype.try_into().expect("dtype word"));

            let role = if index < outputs {
                PublicationRole::Output
            } else {
                PublicationRole::InputGradient
            };
            let logical = if index < outputs {
                index
            } else {
                index - outputs
            };

            let (code, shape, device, payload) = if code == 0 {
                if index < outputs {
                    return Err(ValidationError::process("native output is absent"));
                }

                let input = &stage.inputs().tensors()[logical];
                let base = stage
                    .inputs()
                    .bases()
                    .iter()
                    .find(|base| base.id() == input.base_id())
                    .expect("validated fixture base");
                let code = FixtureDtype::named(base.dtype())
                    .expect("validated fixture dtype")
                    .code;

                (
                    code,
                    input.shape().iter().map(|&dim| dim as u64).collect(),
                    device(request, role).to_string(),
                    None,
                )
            } else {
                let shape = crate::worker::native::decode_shape(&meta)?;
                let dtype = FixtureDtype::coded(code)
                    .ok_or_else(|| ValidationError::process("unknown native capture dtype"))?;
                let gradient_only = matches!(
                    request.timing().expect("ticket").scope(),
                    TimingScope::BackwardOnly | TimingScope::RetainedBackward
                );

                if !gradient_only || index >= outputs {
                    bytes = bytes.saturating_add(
                        shape
                            .iter()
                            .product::<u64>()
                            .saturating_mul(dtype.width as u64),
                    );
                }

                let payload = if capture {
                    let raw = result.export(ExportQuery {
                        ordinal: index as u32,
                        part: PART_VALUES,
                    })?;
                    let payload = values.len() as u32;
                    values.push(EncodedTensor::new(shape.clone(), raw));
                    Some(payload)
                } else {
                    None
                };

                (code, shape, device(request, role).to_string(), payload)
            };

            if capture {
                slots.push(PublicationSlot::new(
                    (ordinal as u32, role, logical as u32),
                    (code, shape, device),
                    payload,
                ));
            }
        }

        if capture {
            self.stages[ordinal] = (slots, values);
        }

        Ok(bytes)
    }

    pub(in crate::worker::native_timed) fn outcome(
        self,
        (request, stages): (&CaseRequest, &StageSet),
        ((elapsed, bytes), (workers, input_bytes)): ((u64, u64), (u32, u64)),
    ) -> Result<WorkerOutcome, ValidationError> {
        let ticket = request.timing().expect("ticket");

        if super::super::Clock::for_request(request) == super::super::Clock::Collect {
            return Ok(WorkerOutcome::Timed {
                facts: crate::worker::TimedFacts::new(
                    elapsed,
                    (
                        0,
                        input_bytes.saturating_add(bytes),
                        input_bytes.saturating_add(bytes),
                        input_bytes.saturating_add(bytes),
                    ),
                )
                .with_output(bytes, ticket.iterations())
                .with_grant(workers, 0)
                .with_flags(crate::worker::timed_paths::FLAG_FENCE),
                owner_walls: Vec::new(),
                paths: Vec::new(),
            });
        }

        let mut publications = Vec::new();
        let mut slots = Vec::new();
        for (stage_slots, stage_values) in self.stages {
            if stage_slots.is_empty() {
                return Err(ValidationError::process(
                    "lifecycle did not capture every immutable stage",
                ));
            }

            let offset = publications.len() as u32;
            for slot in stage_slots {
                slots.push(PublicationSlot::new(
                    (slot.stage(), slot.role(), slot.ordinal()),
                    (
                        slot.dtype(),
                        slot.shape().to_vec(),
                        slot.device().to_string(),
                    ),
                    slot.payload().map(|index| index + offset),
                ));
            }

            publications.extend(stage_values);
        }

        stages.validate_capture(&slots)?;

        let facts = crate::worker::CompletedFacts::new(ticket, vec![ticket.iterations()], bytes)
            .with_observations(
                (workers, 0),
                crate::worker::timed_paths::FLAG_FENCE | crate::worker::wire::proof::RETIRED,
            )
            .with_slots(slots);

        facts.verify(ticket)?;
        facts.verify_publications(&publications)?;

        Ok(WorkerOutcome::Completed {
            facts,
            publications,
            paths: Vec::new(),
        })
    }
}

fn device(request: &CaseRequest, role: PublicationRole) -> &'static str {
    match crate::developer::cuda::transfer_direction(request) {
        Some(0) if role == PublicationRole::InputGradient => "cpu",
        Some(1) if role == PublicationRole::Output => "cpu",
        _ if crate::worker::native_device::cuda(request) => "cuda:0",
        _ => "cpu",
    }
}
