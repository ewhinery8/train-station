use super::{EncodedTensor, GradSlot, PathId, WorkerOutcome};
use crate::worker::ProtocolLimits;
use crate::{ValidationError, ValidationErrorKind};

pub(super) fn decode_outputs(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    if payload.len().saturating_sub(*offset) < 4 {
        return Err(wire_parse("output count"));
    }

    let count = take_u32(payload, offset) as usize;

    if count > limits.max_tensor_count() {
        return Err(wire_parse("output count exceeds limit"));
    }

    let mut tensors = Vec::with_capacity(count);
    for _ in 0..count {
        tensors.push(decode_tensor(payload, offset, limits)?);
    }

    Ok(WorkerOutcome::Outputs(tensors))
}

pub(super) fn decode_checked(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    let outputs = decode_tensor_list(payload, offset, limits)?;

    if payload.len().saturating_sub(*offset) < 4 {
        return Err(wire_parse("grad count"));
    }

    let grad_count = take_u32(payload, offset) as usize;

    if grad_count > limits.max_tensor_count() {
        return Err(wire_parse("grad count exceeds limit"));
    }

    let mut grads = Vec::with_capacity(grad_count);
    for _ in 0..grad_count {
        let present = *payload.get(*offset).ok_or_else(|| wire_parse("grad tag"))?;
        *offset += 1;
        grads.push(if present == 0 {
            GradSlot::Unused
        } else {
            GradSlot::Defined(decode_tensor(payload, offset, limits)?)
        });
    }

    let paths = decode_paths(payload, offset, limits)?;

    Ok(WorkerOutcome::Checked {
        outputs,
        grads,
        paths,
    })
}

pub(super) fn encode_paths(
    payload: &mut Vec<u8>,
    paths: &[PathId],
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    let count = u32::try_from(paths.len())
        .map_err(|_| ValidationError::new(ValidationErrorKind::Codec, "path count exceeds u32"))?;
    payload.extend_from_slice(&count.to_le_bytes());

    for path in paths {
        push_len16(payload, path.name.as_bytes(), limits)?;
        push_len16(payload, path.version.as_bytes(), limits)?;
        push_len16(payload, path.configuration.as_bytes(), limits)?;
        payload.extend_from_slice(&path.workers.to_le_bytes());
    }

    Ok(())
}

pub(super) fn decode_paths(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<Vec<PathId>, ValidationError> {
    if payload.len().saturating_sub(*offset) < 4 {
        return Err(wire_parse("path count"));
    }

    let path_count = take_u32(payload, offset) as usize;

    if path_count > limits.max_tensor_count() {
        return Err(wire_parse("path count exceeds limit"));
    }

    let mut paths = Vec::with_capacity(path_count);
    for _ in 0..path_count {
        let name = bytes_to_string(read_len16(payload, offset, limits)?.to_vec())?;
        let version = bytes_to_string(read_len16(payload, offset, limits)?.to_vec())?;
        let configuration = bytes_to_string(read_len16(payload, offset, limits)?.to_vec())?;
        if payload.len().saturating_sub(*offset) < 4 {
            return Err(wire_parse("path workers"));
        }
        let workers = take_u32(payload, offset);
        paths.push(PathId::with_schedule(
            (name, version),
            (configuration, workers),
        ));
    }

    Ok(paths)
}

pub(super) fn encode_tensor_list(
    payload: &mut Vec<u8>,
    tensors: &[EncodedTensor],
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    let count = u32::try_from(tensors.len()).map_err(|_| {
        ValidationError::new(ValidationErrorKind::Codec, "output count exceeds u32")
    })?;

    payload.extend_from_slice(&count.to_le_bytes());

    for tensor in tensors {
        encode_tensor(payload, tensor, limits)?;
    }

    Ok(())
}

pub(super) fn decode_tensor_list(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<Vec<EncodedTensor>, ValidationError> {
    if payload.len().saturating_sub(*offset) < 4 {
        return Err(wire_parse("output count"));
    }

    let count = take_u32(payload, offset) as usize;

    if count > limits.max_tensor_count() {
        return Err(wire_parse("output count exceeds limit"));
    }

    let mut tensors = Vec::with_capacity(count);
    for _ in 0..count {
        tensors.push(decode_tensor(payload, offset, limits)?);
    }

    Ok(tensors)
}

pub(super) fn decode_failure(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    let tag = *payload
        .get(*offset)
        .ok_or_else(|| wire_parse("failure kind"))?;
    *offset += 1;
    let kind = from_kind_tag(tag).ok_or_else(|| wire_parse("failure kind"))?;
    let message = bytes_to_string(read_len16(payload, offset, limits)?.to_vec())?;

    let (operation_kind, mutation_atomic) = if kind == ValidationErrorKind::Operation {
        let op_tag = *payload
            .get(*offset)
            .ok_or_else(|| wire_parse("operation kind"))?;
        *offset += 1;
        let atomic = *payload
            .get(*offset)
            .ok_or_else(|| wire_parse("mutation atomic"))?;
        *offset += 1;
        (
            Some(from_operation_kind_tag(op_tag).ok_or_else(|| wire_parse("operation kind"))?),
            atomic != 0,
        )
    } else {
        (None, true)
    };

    Ok(WorkerOutcome::Failure {
        kind,
        message,
        operation_kind,
        mutation_atomic,
    })
}

pub(super) fn encode_tensor(
    payload: &mut Vec<u8>,
    tensor: &EncodedTensor,
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    if tensor.shape.len() > limits.max_rank() {
        return Err(wire_parse("encoded rank exceeds limit"));
    }

    let rank = u32::try_from(tensor.shape.len())
        .map_err(|_| ValidationError::new(ValidationErrorKind::Codec, "rank exceeds u32"))?;
    payload.extend_from_slice(&rank.to_le_bytes());

    for dim in &tensor.shape {
        payload.extend_from_slice(&dim.to_le_bytes());
    }

    push_len32(payload, &tensor.bytes, limits)
}

pub(super) fn decode_tensor(
    payload: &[u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<EncodedTensor, ValidationError> {
    if payload.len().saturating_sub(*offset) < 4 {
        return Err(wire_parse("tensor rank"));
    }

    let rank = take_u32(payload, offset) as usize;

    if rank > limits.max_rank() {
        return Err(wire_parse("encoded rank exceeds limit"));
    }

    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        if payload.len().saturating_sub(*offset) < 8 {
            return Err(wire_parse("tensor shape"));
        }
        shape.push(take_u64(payload, offset));
    }

    let bytes = read_len32(payload, offset, limits)?.to_vec();

    Ok(EncodedTensor { shape, bytes })
}

pub(super) fn push_len16(
    payload: &mut Vec<u8>,
    bytes: &[u8],
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    if bytes.len() > limits.max_decoded_alloc() {
        return Err(wire_parse("length exceeds decoded allocation limit"));
    }

    let len = u16::try_from(bytes.len())
        .map_err(|_| ValidationError::new(ValidationErrorKind::Codec, "length exceeds u16"))?;

    payload.extend_from_slice(&len.to_le_bytes());
    payload.extend_from_slice(bytes);

    Ok(())
}

pub(super) fn push_len32(
    payload: &mut Vec<u8>,
    bytes: &[u8],
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    if bytes.len() > limits.max_decoded_alloc() {
        return Err(wire_parse("length exceeds decoded allocation limit"));
    }

    let len = u32::try_from(bytes.len())
        .map_err(|_| ValidationError::new(ValidationErrorKind::Codec, "length exceeds u32"))?;

    payload.extend_from_slice(&len.to_le_bytes());
    payload.extend_from_slice(bytes);

    Ok(())
}

pub(super) fn read_len16<'a>(
    payload: &'a [u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<&'a [u8], ValidationError> {
    if payload.len().saturating_sub(*offset) < 2 {
        return Err(wire_parse("truncated length"));
    }
    let len = take_u16(payload, offset) as usize;
    take_bytes(payload, offset, (len, limits))
}

pub(super) fn read_len32<'a>(
    payload: &'a [u8],
    offset: &mut usize,
    limits: ProtocolLimits,
) -> Result<&'a [u8], ValidationError> {
    if payload.len().saturating_sub(*offset) < 4 {
        return Err(wire_parse("truncated length"));
    }
    let len = take_u32(payload, offset) as usize;
    take_bytes(payload, offset, (len, limits))
}

/// Reads a little-endian `u16` and advances `offset`; the caller has already
/// checked that two bytes remain.
fn take_u16(payload: &[u8], offset: &mut usize) -> u16 {
    u16::from_le_bytes(take_array(payload, offset))
}

/// Reads a little-endian `u32` and advances `offset`; the caller has already
/// checked that four bytes remain.
fn take_u32(payload: &[u8], offset: &mut usize) -> u32 {
    u32::from_le_bytes(take_array(payload, offset))
}

/// Reads a little-endian `u64` and advances `offset`; the caller has already
/// checked that eight bytes remain.
fn take_u64(payload: &[u8], offset: &mut usize) -> u64 {
    u64::from_le_bytes(take_array(payload, offset))
}

fn take_array<const WIDTH: usize>(payload: &[u8], offset: &mut usize) -> [u8; WIDTH] {
    let mut bytes = [0; WIDTH];
    bytes.copy_from_slice(&payload[*offset..*offset + WIDTH]);
    *offset += WIDTH;
    bytes
}

pub(super) fn take_bytes<'a>(
    payload: &'a [u8],
    offset: &mut usize,
    need: (usize, ProtocolLimits),
) -> Result<&'a [u8], ValidationError> {
    let (len, limits) = need;
    if len > limits.max_decoded_alloc() {
        return Err(wire_parse("length exceeds decoded allocation limit"));
    }

    let end = offset
        .checked_add(len)
        .ok_or_else(|| wire_parse("length overflow"))?;

    if end > payload.len() {
        return Err(wire_parse("truncated payload"));
    }

    let slice = &payload[*offset..end];
    *offset = end;

    Ok(slice)
}

pub(super) fn bytes_to_string(bytes: Vec<u8>) -> Result<String, ValidationError> {
    String::from_utf8(bytes).map_err(|_| wire_parse("utf-8"))
}

pub(super) fn kind_tag(kind: ValidationErrorKind) -> u8 {
    match kind {
        ValidationErrorKind::Setup => 0,
        ValidationErrorKind::Parse => 1,
        ValidationErrorKind::Codec => 2,
        ValidationErrorKind::Process => 3,
        ValidationErrorKind::Operation => 4,
    }
}

pub(super) fn from_kind_tag(tag: u8) -> Option<ValidationErrorKind> {
    match tag {
        0 => Some(ValidationErrorKind::Setup),
        1 => Some(ValidationErrorKind::Parse),
        2 => Some(ValidationErrorKind::Codec),
        3 => Some(ValidationErrorKind::Process),
        4 => Some(ValidationErrorKind::Operation),
        _ => None,
    }
}

pub(super) fn operation_kind_tag(kind: Option<train_station::ErrorKind>) -> u8 {
    match kind {
        Some(train_station::ErrorKind::Shape) => 0,
        Some(train_station::ErrorKind::Dtype) => 1,
        Some(train_station::ErrorKind::Device) => 2,
        Some(train_station::ErrorKind::Layout) => 3,
        Some(train_station::ErrorKind::Allocation) => 4,
        Some(train_station::ErrorKind::Execution) => 5,
        Some(train_station::ErrorKind::Gradient) => 6,
        Some(train_station::ErrorKind::Catalog) => 7,
        Some(train_station::ErrorKind::Index) => 8,
        Some(train_station::ErrorKind::Transfer) => 9,
        // Future classifications have no tag in this wire version.
        _ => 255,
    }
}

pub(super) fn from_operation_kind_tag(tag: u8) -> Option<train_station::ErrorKind> {
    match tag {
        0 => Some(train_station::ErrorKind::Shape),
        1 => Some(train_station::ErrorKind::Dtype),
        2 => Some(train_station::ErrorKind::Device),
        3 => Some(train_station::ErrorKind::Layout),
        4 => Some(train_station::ErrorKind::Allocation),
        5 => Some(train_station::ErrorKind::Execution),
        6 => Some(train_station::ErrorKind::Gradient),
        7 => Some(train_station::ErrorKind::Catalog),
        8 => Some(train_station::ErrorKind::Index),
        9 => Some(train_station::ErrorKind::Transfer),
        _ => None,
    }
}

pub(super) fn wire_parse(message: &'static str) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Parse, message)
}
