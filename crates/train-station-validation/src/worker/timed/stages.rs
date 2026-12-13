//! Immutable lifecycle inputs shared by the candidate and both reference frontends.

use train_station::runtime::CpuThreading;

use crate::worker::{CaseRequest, ProtocolLimits, TimingPattern, TimingTicket};
use crate::{Fixture, ValidationError};

pub(super) use super::stage_admission::permission_from_header;
use super::stage_admission::{MAGIC, VERSION, stage_count};

// Transport admission has already enforced the negotiated frame ceiling. The frozen
// lifecycle corpus includes a 154 MB owned input; legacy literal clocks keep their own cap.
pub(crate) const LIMITS: ProtocolLimits = ProtocolLimits::scaled(512 * 1024 * 1024);

#[inline]
pub(super) fn input_limits(request: &CaseRequest) -> ProtocolLimits {
    if StageSet::is_envelope(request.fixture()) {
        LIMITS
    } else {
        super::LITERAL_BINARY_TIMING_LIMITS
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Stage {
    attributes: Vec<u8>,
    inputs: Fixture,
    seed: Option<Fixture>,
}

impl Stage {
    pub(crate) fn new(attributes: Vec<u8>, inputs: Fixture, seed: Option<Fixture>) -> Self {
        Self {
            attributes,
            inputs,
            seed,
        }
    }

    #[inline]
    pub(crate) fn attributes(&self) -> &[u8] {
        &self.attributes
    }

    #[inline]
    pub(crate) const fn inputs(&self) -> &Fixture {
        &self.inputs
    }

    #[inline]
    pub(crate) const fn seed(&self) -> Option<&Fixture> {
        self.seed.as_ref()
    }

    /// Rebuild consumable view history against the same imported storage leaves.
    pub(super) fn rebind(
        &self,
        inputs: &[train_station::Tensor],
        leaves: &[Option<train_station::Tensor>],
    ) -> Result<Vec<train_station::Tensor>, ValidationError> {
        if inputs.len() != self.inputs.tensors().len() || leaves.len() != inputs.len() {
            return Err(invalid("TSPF prepared input identities differ"));
        }
        self.inputs
            .tensors()
            .iter()
            .enumerate()
            .map(|(ordinal, descriptor)| {
                let leaf = leaves[ordinal].as_ref().or_else(|| {
                    if matches!(
                        descriptor.view_recipe(),
                        crate::ViewRecipe::Identity | crate::ViewRecipe::DetachAlias
                    ) {
                        return None;
                    }
                    self.inputs
                        .tensors()
                        .iter()
                        .enumerate()
                        .find_map(|(other, candidate)| {
                            (candidate.base_id() == descriptor.base_id())
                                .then(|| leaves[other].as_ref())
                                .flatten()
                        })
                });
                match leaf {
                    Some(leaf) => crate::fixture::apply_recipe(leaf, descriptor.view_recipe()),
                    None => Ok(inputs[ordinal].clone()),
                }
            })
            .collect()
    }

    /// Rebuild the exact stage without retaining the outer lifecycle ticket or envelope.
    #[cfg(test)]
    pub(crate) fn request(&self, parent: &CaseRequest) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            parent.case_id(),
            (parent.operation_name(), parent.semantic_version()),
            (self.attributes().to_vec(), self.inputs.encode_with(LIMITS)?),
        ))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StageSet {
    permission: CpuThreading,
    stages: Vec<Stage>,
}

impl StageSet {
    #[inline]
    pub(crate) fn is_envelope(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    #[inline]
    pub(crate) fn stages(&self) -> &[Stage] {
        &self.stages
    }

    #[inline]
    pub(crate) const fn helper_permission(&self) -> CpuThreading {
        self.permission
    }

    pub(crate) fn new(permission: CpuThreading, stages: Vec<Stage>) -> Self {
        Self { permission, stages }
    }

    pub(crate) fn decode(
        bytes: &[u8],
        ticket: TimingTicket,
        limits: ProtocolLimits,
    ) -> Result<Self, ValidationError> {
        if bytes.len() > limits.max_fixture_bytes() || !Self::is_envelope(bytes) {
            return Err(invalid("missing or oversized TSPF envelope"));
        }
        let permission = permission_from_header(bytes)?;

        let mut input = Input {
            bytes,
            offset: 12,
            limits,
        };

        let count = input.word()? as usize;
        if count != stage_count(ticket) {
            return Err(invalid("TSPF stage count differs from lifecycle"));
        }

        let mut stages = Vec::with_capacity(count);
        for ordinal in 0..count {
            if input.word()? as usize != ordinal {
                return Err(invalid("TSPF stage order differs"));
            }
            let attributes = input.blob()?.to_vec();
            let inputs = Fixture::decode_with(input.blob()?, limits)?;
            let bytes = input.blob()?;
            let seed = if bytes.is_empty() {
                None
            } else {
                Some(Fixture::decode_with(bytes, limits)?)
            };

            if let Some(seed) = &seed
                && (seed.tensors().len() != 1
                    || seed.bases().len() != 1
                    || seed.output_ordinals() != [0]
                    || seed.tensors()[0].leaf_id().is_some())
            {
                return Err(invalid("TSPF cotangent must be one untracked typed tensor"));
            }

            stages.push(Stage {
                attributes,
                inputs,
                seed,
            });
        }

        if input.offset != bytes.len() {
            return Err(invalid("trailing TSPF bytes"));
        }

        Ok(Self { permission, stages })
    }

    pub(crate) fn encode(
        &self,
        ticket: TimingTicket,
        limits: ProtocolLimits,
    ) -> Result<Vec<u8>, ValidationError> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(VERSION.to_le_bytes());

        bytes.extend(
            match self.permission {
                CpuThreading::CallerOnly => 1u32,
                CpuThreading::HelpersAllowed => 2u32,
            }
            .to_le_bytes(),
        );

        bytes.extend((self.stages.len() as u32).to_le_bytes());

        for (ordinal, stage) in self.stages.iter().enumerate() {
            bytes.extend((ordinal as u32).to_le_bytes());
            for blob in [
                stage.attributes.clone(),
                stage.inputs.encode_with(limits)?,
                stage
                    .seed
                    .as_ref()
                    .map(|seed| seed.encode_with(limits))
                    .transpose()?
                    .unwrap_or_default(),
            ] {
                let length =
                    u32::try_from(blob.len()).map_err(|_| invalid("TSPF blob too large"))?;
                bytes.extend(length.to_le_bytes());
                bytes.extend(blob);
            }
        }

        Self::decode(&bytes, ticket, limits)?;
        Ok(bytes)
    }

    pub(crate) fn validate_request(&self, request: &CaseRequest) -> Result<(), ValidationError> {
        super::stage_admission::validate(request, self)?;
        if request.operation_name() == "graph_probe"
            && matches!(request.attributes().get(..4), Some(opcode) if opcode == 29u32.to_le_bytes() || opcode == 30u32.to_le_bytes())
        {
            let ticket = request
                .timing()
                .ok_or_else(|| invalid("lifecycle probe needs a ticket"))?;

            let (words, rest) = request.attributes().as_chunks::<4>();
            let expected = if words[0] == 29u32.to_le_bytes() {
                7
            } else {
                5
            };

            if !rest.is_empty() || words.len() != expected {
                return Err(invalid("lifecycle probe attributes differ"));
            }

            let workers = u32::from_le_bytes(words[expected - 1]);
            let cache_control = words[0] == 30u32.to_le_bytes()
                && matches!(
                    crate::worker::experiment_controls::Control::parse(request.force_path())?,
                    Some(crate::worker::experiment_controls::Control::CacheCap(_))
                );

            let proof = request.run_kind() == crate::worker::RunKind::DispatchProof;
            let timed = request.run_kind() == crate::worker::RunKind::Forward;

            if (!proof && !timed)
                || (proof && (ticket.iterations() != 1 || ticket.warmup() != 0))
                || ticket.scope() != crate::worker::TimingScope::ForwardCold
                || ticket.owners() > 1
                || ticket.tracking() != 0
                || (request.force_path().is_some() && !cache_control)
                || ticket.workers() != workers
                || ticket.pattern() != TimingPattern::Repeated
                || self.permission != CpuThreading::HelpersAllowed
            {
                return Err(invalid(
                    "memory and handoff probes require cold completed lifecycles; proof has one call",
                ));
            }
        }
        if request.operation_name() == "graph_probe"
            && request.attributes().get(..4) == Some(19u32.to_le_bytes().as_slice())
            && request
                .timing()
                .is_some_and(|ticket| ticket.scope() == crate::worker::TimingScope::ForwardWarm)
            && !super::is_prepared_stateful(request)
        {
            return Err(invalid(
                "warm workload has no prepared mutable-state reset owner",
            ));
        }

        if self.stages.len() == 2 {
            let ticket = request
                .timing()
                .ok_or_else(|| invalid("TSPF requires a lifecycle ticket"))?;
            if ticket.scope() != crate::worker::TimingScope::ForwardWarm
                || request.operation_name() == "copy"
                || self.stages[0].inputs.tensors().len() != self.stages[1].inputs.tensors().len()
            {
                return Err(invalid(
                    "alternating TSPF requires warm forward, equal input counts and an actual per-stage owner",
                ));
            }
        }

        if request.seed().is_some() || self.stages[0].attributes != request.attributes() {
            return Err(invalid(
                "TSPF outer attributes or cotangent differ from stages",
            ));
        }

        if self.stages.len() == 2
            && self
                .stages
                .iter()
                .any(|stage| stage.attributes != self.stages[0].attributes)
        {
            return Err(invalid("alternating TSPF operation attributes must agree"));
        }

        let ticket = request
            .timing()
            .ok_or_else(|| invalid("TSPF requires a lifecycle ticket"))?;

        let backward = matches!(
            ticket.scope(),
            crate::worker::TimingScope::ForwardBackward
                | crate::worker::TimingScope::BackwardOnly
                | crate::worker::TimingScope::RetainedBackward
        );

        for stage in &self.stages {
            if stage.seed.is_some() != backward {
                return Err(invalid("TSPF cotangent presence differs from lifecycle"));
            }
            for (ordinal, tensor) in stage.inputs.tensors().iter().enumerate() {
                if tensor.leaf_id().is_some() != (backward && ticket.tracks(ordinal)) {
                    return Err(invalid("TSPF leaf identities differ from gradient demand"));
                }
            }
        }
        Ok(())
    }

    /// A metadata-only legacy receipt cannot certify a declared immutable stage.
    pub(crate) fn validate_capture(
        &self,
        slots: &[crate::worker::PublicationSlot],
    ) -> Result<(), ValidationError> {
        if slots
            .iter()
            .any(|slot| slot.stage() as usize >= self.stages.len())
        {
            return Err(invalid("TSPF capture has an undeclared stage"));
        }

        for (ordinal, stage) in self.stages.iter().enumerate() {
            let slots: Vec<_> = slots
                .iter()
                .filter(|slot| slot.stage() as usize == ordinal)
                .collect();

            if !slots
                .iter()
                .any(|slot| slot.role() == crate::worker::PublicationRole::Output)
            {
                return Err(invalid("TSPF capture omitted a stage output"));
            }

            let gradients: Vec<_> = slots
                .iter()
                .filter(|slot| slot.role() == crate::worker::PublicationRole::InputGradient)
                .collect();

            if gradients.len() != stage.inputs.tensors().len()
                || gradients
                    .iter()
                    .enumerate()
                    .any(|(index, slot)| slot.ordinal() as usize != index)
            {
                return Err(invalid("TSPF capture omitted an input gradient slot"));
            }
        }

        Ok(())
    }
}

struct Input<'a> {
    bytes: &'a [u8],
    offset: usize,
    limits: ProtocolLimits,
}

impl<'a> Input<'a> {
    fn word(&mut self) -> Result<u32, ValidationError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("word width")))
    }

    fn blob(&mut self) -> Result<&'a [u8], ValidationError> {
        let length = self.word()? as usize;
        if length > self.limits.max_fixture_bytes() || length > self.limits.max_decoded_alloc() {
            return Err(invalid("TSPF blob exceeds negotiated limit"));
        }
        self.take(length)
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], ValidationError> {
        let bytes = self
            .bytes
            .get(self.offset..)
            .and_then(|tail| tail.get(..length))
            .ok_or_else(|| invalid("truncated TSPF envelope"))?;

        self.offset += length;

        Ok(bytes)
    }
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}
