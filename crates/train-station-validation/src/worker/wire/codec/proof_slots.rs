use super::helpers::{bytes_to_string, push_len16, read_len16, wire_parse};
use crate::ValidationError;
use crate::worker::{ProtocolLimits, PublicationRole, PublicationSlot};

pub(super) fn encode(
    bytes: &mut Vec<u8>,
    slots: &[PublicationSlot],
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    if slots.len() > limits.max_tensor_count() {
        return Err(wire_parse("proof slot count exceeds limit"));
    }

    bytes.extend((slots.len() as u32).to_le_bytes());

    for slot in slots {
        if slot.shape().len() > limits.max_rank() {
            return Err(wire_parse("proof slot rank exceeds limit"));
        }

        bytes.extend(slot.stage().to_le_bytes());
        bytes.push(match slot.role() {
            PublicationRole::Output => 0,
            PublicationRole::InputGradient => 1,
        });
        bytes.extend(slot.ordinal().to_le_bytes());
        bytes.extend(slot.dtype().to_le_bytes());
        push_len16(bytes, slot.device().as_bytes(), limits)?;
        bytes.extend((slot.shape().len() as u32).to_le_bytes());
        for &dimension in slot.shape() {
            bytes.extend(dimension.to_le_bytes());
        }
        bytes.push(u8::from(slot.payload().is_some()));
        if let Some(index) = slot.payload() {
            bytes.extend(index.to_le_bytes());
        }
    }

    Ok(())
}

pub(super) fn decode(
    bytes: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<Vec<PublicationSlot>, ValidationError> {
    let count = u32::from_le_bytes(take(bytes, offset)?) as usize;

    if count > limits.max_tensor_count() {
        return Err(wire_parse("proof slot count exceeds limit"));
    }

    let mut slots = Vec::with_capacity(count);
    for _ in 0..count {
        let stage = u32::from_le_bytes(take(bytes, offset)?);
        let role = match take::<1>(bytes, offset)?[0] {
            0 => PublicationRole::Output,
            1 => PublicationRole::InputGradient,
            _ => return Err(wire_parse("unknown proof slot role")),
        };
        let ordinal = u32::from_le_bytes(take(bytes, offset)?);
        let dtype = u32::from_le_bytes(take(bytes, offset)?);
        let device = bytes_to_string(read_len16(bytes, offset, limits)?.to_vec())?;
        let rank = u32::from_le_bytes(take(bytes, offset)?) as usize;

        if rank > limits.max_rank() {
            return Err(wire_parse("proof slot rank exceeds limit"));
        }

        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(u64::from_le_bytes(take(bytes, offset)?));
        }

        let payload = match take::<1>(bytes, offset)?[0] {
            0 => None,
            1 => Some(u32::from_le_bytes(take(bytes, offset)?)),
            _ => return Err(wire_parse("unknown proof slot presence")),
        };

        slots.push(PublicationSlot::new(
            (stage, role, ordinal),
            (dtype, shape, device),
            payload,
        ));
    }

    Ok(slots)
}

fn take<const N: usize>(bytes: &[u8], offset: &mut usize) -> Result<[u8; N], ValidationError> {
    let value = bytes
        .get(*offset..)
        .and_then(|tail| tail.get(..N))
        .ok_or_else(|| wire_parse("truncated proof slot"))?;
    *offset += N;

    Ok(value.try_into().expect("slot field width"))
}
