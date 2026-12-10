//! Optional timing ticket and fenced kernel-elapsed reply.
//!
//! Absent tickets leave the V1 request bytes unchanged.

use super::ticket::{TimedFacts, TimingMutant, TimingPattern, TimingScope, TimingTicket};
use crate::{ValidationError, ValidationErrorKind};

const TICKET_MAGIC: &[u8; 4] = b"TSTM";

pub(super) fn append_ticket(payload: &mut Vec<u8>, ticket: TimingTicket) {
    payload.extend_from_slice(TICKET_MAGIC);
    payload.push(ticket.scope.as_u8());
    payload.push(ticket.mutant.as_u8());
    payload.extend_from_slice(&ticket.warmup.to_le_bytes());
    payload.extend_from_slice(&ticket.iterations.to_le_bytes());
    payload.extend_from_slice(&ticket.workers.to_le_bytes());
    payload.push(ticket.rank_a);
    payload.push(ticket.rank_b);
    for dim in ticket.dims_a {
        payload.extend_from_slice(&dim.to_le_bytes());
    }
    for dim in ticket.dims_b {
        payload.extend_from_slice(&dim.to_le_bytes());
    }
    payload.extend_from_slice(&ticket.owners.to_le_bytes());
    payload.push(ticket.tracking);
    payload.push(ticket.pattern.as_u8());
}

pub(super) fn take_ticket(
    payload: &[u8],
    offset: &mut usize,
) -> Result<Option<TimingTicket>, ValidationError> {
    if *offset == payload.len() {
        return Ok(None);
    }
    if payload.len().saturating_sub(*offset) < 4 || &payload[*offset..*offset + 4] != TICKET_MAGIC {
        return Err(wire_parse("trailing request bytes"));
    }
    *offset += 4;
    let scope = TimingScope::from_u8(read_u8(payload, offset)?)
        .ok_or_else(|| wire_parse("timing scope"))?;
    let mutant = TimingMutant::from_u8(read_u8(payload, offset)?)
        .ok_or_else(|| wire_parse("timing mutant"))?;
    let warmup = read_u16(payload, offset)?;
    let iterations = read_u32(payload, offset)?;
    let workers = read_u32(payload, offset)?;
    let rank_a = read_u8(payload, offset)?;
    let rank_b = read_u8(payload, offset)?;
    let dims_a = [
        read_u32(payload, offset)?,
        read_u32(payload, offset)?,
        read_u32(payload, offset)?,
    ];
    let dims_b = [
        read_u32(payload, offset)?,
        read_u32(payload, offset)?,
        read_u32(payload, offset)?,
    ];
    // Pre-owners tickets end after dims_b; missing field means serial (0).
    let owners = if payload.len().saturating_sub(*offset) >= 4 {
        read_u32(payload, offset)?
    } else {
        0
    };
    let tracking = if *offset < payload.len() {
        read_u8(payload, offset)?
    } else {
        3
    };
    let pattern = if *offset < payload.len() {
        TimingPattern::from_u8(read_u8(payload, offset)?)
            .ok_or_else(|| wire_parse("timing pattern"))?
    } else {
        TimingPattern::Repeated
    };
    Ok(Some(
        TimingTicket::new(scope, iterations, workers)
            .with_warmup(warmup)
            .with_mutant(mutant)
            .with_owners(owners)
            .with_tracking(tracking)
            .with_pattern(pattern)
            .with_shape((rank_a, dims_a), (rank_b, dims_b)),
    ))
}

/// Timed facts, then the owner-wall count and walls. Paths follow in the codec.
pub(super) fn push_timed(
    payload: &mut Vec<u8>,
    facts: TimedFacts,
    owner_walls: &[u64],
) -> Result<(), ValidationError> {
    payload.extend_from_slice(&facts.kernel_ns.to_le_bytes());
    payload.extend_from_slice(&facts.flops.to_le_bytes());
    payload.extend_from_slice(&facts.logical_bytes.to_le_bytes());
    payload.extend_from_slice(&facts.issued_bytes.to_le_bytes());
    payload.extend_from_slice(&facts.cache_bytes.to_le_bytes());
    payload.extend_from_slice(&facts.output_bytes.to_le_bytes());
    payload.extend_from_slice(&facts.iterations.to_le_bytes());
    payload.extend_from_slice(&facts.worker_budget.to_le_bytes());
    payload.extend_from_slice(&facts.admitted_workers.to_le_bytes());
    payload.push(facts.isa);
    payload.push(facts.flags);
    let count = u32::try_from(owner_walls.len()).map_err(|_| wire_parse("owner count"))?;
    payload.extend_from_slice(&count.to_le_bytes());
    for wall in owner_walls {
        payload.extend_from_slice(&wall.to_le_bytes());
    }
    Ok(())
}

pub(super) fn take_timed(
    payload: &[u8],
    offset: &mut usize,
) -> Result<(TimedFacts, Vec<u64>), ValidationError> {
    let kernel_ns = read_u64(payload, offset)?;
    let flops = read_u64(payload, offset)?;
    let logical_bytes = read_u64(payload, offset)?;
    let issued_bytes = read_u64(payload, offset)?;
    let cache_bytes = read_u64(payload, offset)?;
    let output_bytes = read_u64(payload, offset)?;
    let iterations = read_u32(payload, offset)?;
    let worker_budget = read_u32(payload, offset)?;
    let admitted_workers = read_u32(payload, offset)?;
    let isa = read_u8(payload, offset)?;
    let flags = read_u8(payload, offset)?;
    let facts = TimedFacts::new(kernel_ns, (flops, logical_bytes, issued_bytes, cache_bytes))
        .with_output(output_bytes, iterations)
        .with_grant(worker_budget, admitted_workers)
        .with_isa(isa)
        .with_flags(flags);
    let count = read_u32(payload, offset)? as usize;
    if count > payload.len().saturating_sub(*offset) / 8 {
        return Err(wire_parse("owner count exceeds payload"));
    }
    let mut owner_walls = Vec::with_capacity(count);
    for _ in 0..count {
        owner_walls.push(read_u64(payload, offset)?);
    }
    Ok((facts, owner_walls))
}

fn read_u8(payload: &[u8], offset: &mut usize) -> Result<u8, ValidationError> {
    let byte = *payload
        .get(*offset)
        .ok_or_else(|| wire_parse("timing byte"))?;
    *offset += 1;
    Ok(byte)
}

fn read_u16(payload: &[u8], offset: &mut usize) -> Result<u16, ValidationError> {
    let bytes = read_array::<2>(payload, offset)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32(payload: &[u8], offset: &mut usize) -> Result<u32, ValidationError> {
    let bytes = read_array::<4>(payload, offset)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(payload: &[u8], offset: &mut usize) -> Result<u64, ValidationError> {
    let bytes = read_array::<8>(payload, offset)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_array<const N: usize>(
    payload: &[u8],
    offset: &mut usize,
) -> Result<[u8; N], ValidationError> {
    if payload.len().saturating_sub(*offset) < N {
        return Err(wire_parse("timing truncated"));
    }
    let mut bytes = [0u8; N];
    bytes.copy_from_slice(&payload[*offset..*offset + N]);
    *offset += N;
    Ok(bytes)
}

fn wire_parse(message: &'static str) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Parse, message)
}

#[cfg(test)]
mod tests;
