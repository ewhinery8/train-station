//! Length-prefixed encode/decode for handshake, request, and outcome frames.

use super::{
    CaseRequest, EncodedTensor, ForcePath, GradSlot, Handshake, PathId, RunKind, WorkerOutcome,
};
use crate::worker::{MessageKind, ProtocolLimits, WorkerRole, encode_frame};
use crate::{ValidationError, ValidationErrorKind};

const HANDSHAKE_MAGIC: &[u8; 4] = b"TSWP";
const HANDSHAKE_VERSION: u8 = 1;

impl Handshake {
    pub fn encode(self) -> Result<Vec<u8>, ValidationError> {
        let max = u32::try_from(self.max_frame).map_err(|_| {
            ValidationError::new(ValidationErrorKind::Codec, "max_frame exceeds u32")
        })?;

        let mut payload = Vec::with_capacity(9);
        payload.extend_from_slice(HANDSHAKE_MAGIC);
        payload.push(HANDSHAKE_VERSION);
        payload.push(self.role.as_u8());
        payload.extend_from_slice(&max.to_le_bytes());

        encode_frame(MessageKind::Handshake, &payload)
    }

    pub fn decode(payload: &[u8]) -> Result<Self, ValidationError> {
        if payload.len() != 10 {
            return Err(wire_parse("handshake payload length"));
        }
        if &payload[..4] != HANDSHAKE_MAGIC {
            return Err(wire_parse("handshake magic"));
        }
        if payload[4] != HANDSHAKE_VERSION {
            return Err(wire_parse("handshake version"));
        }

        let role = WorkerRole::from_u8(payload[5]).ok_or_else(|| wire_parse("handshake role"))?;
        let max_frame = u32::from_le_bytes(payload[6..10].try_into().expect("max_frame")) as usize;

        Ok(Self { role, max_frame })
    }
}

impl CaseRequest {
    pub fn encode(&self, limits: ProtocolLimits) -> Result<Vec<u8>, ValidationError> {
        if self.run_kind == RunKind::DispatchProof && self.timing.is_none() {
            return Err(wire_parse("lifecycle proof requires a ticket"));
        }

        let mut payload = Vec::new();
        push_len16(&mut payload, self.case_id.as_bytes(), limits)?;
        push_len16(&mut payload, self.operation_name.as_bytes(), limits)?;
        push_len16(&mut payload, self.semantic_version.as_bytes(), limits)?;
        push_len32(&mut payload, &self.attributes, limits)?;
        push_len32(&mut payload, &self.fixture, limits)?;

        if self.run_kind != RunKind::Forward
            || self.force_path.is_some()
            || self.seed.is_some()
            || self.timing.is_some()
        {
            payload.push(self.run_kind.as_u8());
            match &self.force_path {
                Some(force) => {
                    if let (Some(configuration), Some(workers)) =
                        (&force.configuration, force.workers)
                    {
                        payload.push(2);
                        push_len16(&mut payload, force.name.as_bytes(), limits)?;
                        push_len16(&mut payload, force.version.as_bytes(), limits)?;
                        push_len16(&mut payload, configuration.as_bytes(), limits)?;
                        payload.extend_from_slice(&workers.to_le_bytes());
                    } else {
                        payload.push(1);
                        push_len16(&mut payload, force.name.as_bytes(), limits)?;
                        push_len16(&mut payload, force.version.as_bytes(), limits)?;
                    }
                }
                None => payload.push(0),
            }
            match &self.seed {
                Some(seed) => {
                    payload.push(1);
                    encode_tensor(&mut payload, seed, limits)?;
                }
                None => payload.push(0),
            }
        }

        if let Some(ticket) = self.timing {
            super::elapsed::append_ticket(&mut payload, ticket);
        }

        crate::worker::encode_frame_with(MessageKind::Request, &payload, limits)
    }

    pub fn decode(payload: &[u8], limits: ProtocolLimits) -> Result<Self, ValidationError> {
        let mut offset = 0;
        let case_id = read_len16(payload, &mut offset, limits)?.to_vec();
        let operation_name = read_len16(payload, &mut offset, limits)?.to_vec();
        let semantic_version = read_len16(payload, &mut offset, limits)?.to_vec();
        let attributes = read_len32(payload, &mut offset, limits)?.to_vec();
        let fixture = read_len32(payload, &mut offset, limits)?.to_vec();

        let mut run_kind = RunKind::Forward;
        let mut force_path = None;
        let mut seed = None;

        if offset != payload.len() {
            run_kind =
                RunKind::from_u8(*payload.get(offset).ok_or_else(|| wire_parse("run kind"))?)
                    .ok_or_else(|| wire_parse("run kind"))?;
            offset += 1;
            let has_force = *payload
                .get(offset)
                .ok_or_else(|| wire_parse("force flag"))?;
            offset += 1;
            if has_force == 1 {
                let name = bytes_to_string(read_len16(payload, &mut offset, limits)?.to_vec())?;
                let version = bytes_to_string(read_len16(payload, &mut offset, limits)?.to_vec())?;
                force_path = Some(ForcePath::new(name, version));
            } else if has_force == 2 {
                let name = bytes_to_string(read_len16(payload, &mut offset, limits)?.to_vec())?;
                let version = bytes_to_string(read_len16(payload, &mut offset, limits)?.to_vec())?;
                let configuration =
                    bytes_to_string(read_len16(payload, &mut offset, limits)?.to_vec())?;

                if payload.len().saturating_sub(offset) < 4 {
                    return Err(wire_parse("force workers"));
                }
                let workers =
                    u32::from_le_bytes(payload[offset..offset + 4].try_into().expect("workers"));
                offset += 4;
                force_path =
                    Some(ForcePath::new(name, version).with_schedule(configuration, workers));
            } else if has_force != 0 {
                return Err(wire_parse("force flag"));
            }

            let has_seed = *payload.get(offset).ok_or_else(|| wire_parse("seed flag"))?;
            offset += 1;
            if has_seed == 1 {
                seed = Some(decode_tensor(payload, &mut offset, limits)?);
            } else if has_seed != 0 {
                return Err(wire_parse("seed flag"));
            }
        }

        let timing = super::elapsed::take_ticket(payload, &mut offset)?;
        if run_kind == RunKind::DispatchProof && timing.is_none() {
            return Err(wire_parse("lifecycle proof requires a ticket"));
        }
        if offset != payload.len() {
            return Err(wire_parse("trailing request bytes"));
        }

        Ok(Self {
            case_id: bytes_to_string(case_id)?,
            operation_name: bytes_to_string(operation_name)?,
            semantic_version: bytes_to_string(semantic_version)?,
            attributes,
            fixture,
            run_kind,
            force_path,
            seed,
            timing,
        })
    }
}

impl WorkerOutcome {
    pub fn encode(
        &self,
        case_id: &str,
        limits: ProtocolLimits,
    ) -> Result<Vec<u8>, ValidationError> {
        let mut payload = Vec::new();
        push_len16(&mut payload, case_id.as_bytes(), limits)?;

        match self {
            Self::Completed {
                facts,
                publications,
                paths,
            } => {
                payload.push(4);
                proof::encode(&mut payload, (facts, publications, paths), limits)?;
                crate::worker::encode_frame_with(MessageKind::Reply, &payload, limits)
            }
            Self::Outputs(tensors) => {
                payload.push(0);

                let count = u32::try_from(tensors.len()).map_err(|_| {
                    ValidationError::new(ValidationErrorKind::Codec, "output count exceeds u32")
                })?;
                payload.extend_from_slice(&count.to_le_bytes());

                for tensor in tensors {
                    encode_tensor(&mut payload, tensor, limits)?;
                }

                crate::worker::encode_frame_with(MessageKind::Reply, &payload, limits)
            }
            Self::Checked {
                outputs,
                grads,
                paths,
            } => {
                payload.push(2);
                encode_tensor_list(&mut payload, outputs, limits)?;

                let grad_count = u32::try_from(grads.len()).map_err(|_| {
                    ValidationError::new(ValidationErrorKind::Codec, "grad count exceeds u32")
                })?;
                payload.extend_from_slice(&grad_count.to_le_bytes());

                for grad in grads {
                    match grad {
                        GradSlot::Unused => payload.push(0),
                        GradSlot::Defined(tensor) => {
                            payload.push(1);
                            encode_tensor(&mut payload, tensor, limits)?;
                        }
                    }
                }

                encode_paths(&mut payload, paths, limits)?;

                crate::worker::encode_frame_with(MessageKind::Reply, &payload, limits)
            }
            Self::Failure {
                kind,
                message,
                operation_kind,
                mutation_atomic,
            } => {
                payload.push(1);
                payload.push(kind_tag(*kind));
                push_len16(&mut payload, message.as_bytes(), limits)?;

                if *kind == ValidationErrorKind::Operation {
                    payload.push(operation_kind_tag(*operation_kind));
                    payload.push(u8::from(*mutation_atomic));
                }

                crate::worker::encode_frame_with(MessageKind::Error, &payload, limits)
            }
            Self::Timed {
                facts,
                owner_walls,
                paths,
            } => {
                payload.push(3);

                super::elapsed::push_timed(&mut payload, *facts, owner_walls)?;
                encode_paths(&mut payload, paths, limits)?;
                crate::worker::encode_frame_with(MessageKind::Reply, &payload, limits)
            }
        }
    }

    pub fn decode(
        payload: &[u8],
        limits: ProtocolLimits,
    ) -> Result<(String, Self), ValidationError> {
        let mut offset = 0;
        let case_id = bytes_to_string(read_len16(payload, &mut offset, limits)?.to_vec())?;

        let tag = *payload
            .get(offset)
            .ok_or_else(|| wire_parse("outcome tag"))?;
        offset += 1;

        let outcome = match tag {
            0 => decode_outputs(payload, &mut offset, limits)?,
            1 => decode_failure(payload, &mut offset, limits)?,
            2 => decode_checked(payload, &mut offset, limits)?,
            3 => {
                let (facts, owner_walls) = super::elapsed::take_timed(payload, &mut offset)?;
                let paths = decode_paths(payload, &mut offset, limits)?;
                Self::Timed {
                    facts,
                    owner_walls,
                    paths,
                }
            }
            4 => proof::decode(payload, &mut offset, limits)?,
            _ => return Err(wire_parse("unknown outcome tag")),
        };

        if offset != payload.len() {
            return Err(wire_parse("trailing outcome bytes"));
        }

        Ok((case_id, outcome))
    }
}

mod helpers;
mod proof;
mod proof_slots;
use helpers::{
    bytes_to_string, decode_checked, decode_failure, decode_outputs, decode_paths, decode_tensor,
    encode_paths, encode_tensor, encode_tensor_list, kind_tag, operation_kind_tag, push_len16,
    push_len32, read_len16, read_len32, wire_parse,
};
#[cfg(test)]
mod tests;
