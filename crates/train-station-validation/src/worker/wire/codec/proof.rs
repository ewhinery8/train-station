//! Strict completed-lifecycle reply payload, separate from elapsed timing facts.

use super::helpers::{
    decode_paths, decode_tensor_list, encode_paths, encode_tensor_list, wire_parse,
};
use crate::ValidationError;
use crate::worker::wire::elapsed::{append_ticket, take_ticket};
use crate::worker::{CompletedFacts, EncodedTensor, PathId, ProtocolLimits};

pub(super) fn encode(
    payload: &mut Vec<u8>,
    completed: (&CompletedFacts, &[EncodedTensor], &[PathId]),
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    let (facts, publications, paths) = completed;
    facts.verify(facts.ticket())?;
    facts.verify_publications(publications)?;

    append_ticket(payload, facts.ticket());

    let owners = u32::try_from(facts.owner_calls().len()).map_err(|_| wire_parse("owner count"))?;
    payload.extend_from_slice(&owners.to_le_bytes());

    for calls in facts.owner_calls() {
        payload.extend_from_slice(&calls.to_le_bytes());
    }

    payload.extend_from_slice(&facts.output_bytes().to_le_bytes());
    payload.extend_from_slice(&facts.effective_workers().to_le_bytes());
    payload.extend_from_slice(&facts.admitted_workers().to_le_bytes());
    payload.push(facts.flags());

    super::proof_slots::encode(payload, facts.slots(), limits)?;
    encode_tensor_list(payload, publications, limits)?;
    encode_paths(payload, paths, limits)
}

pub(super) fn decode(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<super::WorkerOutcome, ValidationError> {
    let ticket = take_ticket(payload, offset)?.ok_or_else(|| wire_parse("proof ticket missing"))?;

    let owners = u32::from_le_bytes(take(payload, offset)?) as usize;
    if owners > limits.max_tensor_count() || owners != ticket.owners().max(1) as usize {
        return Err(wire_parse("proof owner count"));
    }

    let mut owner_calls = Vec::with_capacity(owners);
    for _ in 0..owners {
        owner_calls.push(u32::from_le_bytes(take(payload, offset)?));
    }

    let output_bytes = u64::from_le_bytes(take(payload, offset)?);
    let effective = u32::from_le_bytes(take(payload, offset)?);
    let admitted = u32::from_le_bytes(take(payload, offset)?);
    let [flags] = take(payload, offset)?;
    let slots = super::proof_slots::decode(payload, offset, limits)?;

    let facts = CompletedFacts::new(ticket, owner_calls, output_bytes)
        .with_observations((effective, admitted), flags)
        .with_slots(slots);

    facts.verify(ticket)?;
    let publications = decode_tensor_list(payload, offset, limits)?;
    facts.verify_publications(&publications)?;

    let paths = decode_paths(payload, offset, limits)?;

    Ok(super::WorkerOutcome::Completed {
        facts,
        publications,
        paths,
    })
}

fn take<const N: usize>(payload: &[u8], offset: &mut usize) -> Result<[u8; N], ValidationError> {
    let bytes = payload
        .get(*offset..)
        .and_then(|tail| tail.get(..N))
        .ok_or_else(|| wire_parse("truncated lifecycle proof"))?;
    *offset += N;
    Ok(bytes.try_into().expect("fixed-width proof field"))
}
