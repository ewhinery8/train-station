//! Length-delimited little-endian frames. Limits are harness bounds, not Tensor caps.

use std::io::Read;

use crate::{ValidationError, ValidationErrorKind};

/// Default maximum encoded frame size, including the length prefix.
pub const DEFAULT_MAX_FRAME: usize = 16 * 1024 * 1024;
const PROTOCOL_VERSION: u8 = 1;
const LENGTH_BYTES: usize = 4;
const HEADER_AFTER_LENGTH: usize = 2;

/// Wire kind for one protocol frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum MessageKind {
    Handshake = 1,
    Request = 2,
    Reply = 3,
    Error = 4,
    /// Metadata-only recipe admission. This frame never carries a completed sample.
    Admission = 5,
}

impl MessageKind {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Handshake),
            2 => Some(Self::Request),
            3 => Some(Self::Reply),
            4 => Some(Self::Error),
            5 => Some(Self::Admission),
            _ => None,
        }
    }
}

/// Negotiated decode ceilings. Frame size is never a Tensor capability limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ProtocolLimits {
    max_frame: usize,
    max_fixture_bytes: usize,
    max_rank: usize,
    max_tensor_count: usize,
    max_nesting: usize,
    max_decoded_alloc: usize,
}

impl ProtocolLimits {
    pub const DEFAULT: Self = Self {
        max_frame: DEFAULT_MAX_FRAME,
        max_fixture_bytes: DEFAULT_MAX_FRAME,
        max_rank: 17,
        max_tensor_count: 4096,
        max_nesting: 64,
        max_decoded_alloc: DEFAULT_MAX_FRAME,
    };

    #[inline]
    pub const fn new(max_frame: usize) -> Self {
        let mut limits = Self::DEFAULT;
        limits.max_frame = max_frame;
        limits
    }

    /// Ceilings for a frame of `max_frame` bytes: the fixture and any one decoded
    /// allocation may fill it. The default frame gives back [`Self::DEFAULT`].
    #[inline]
    pub const fn scaled(max_frame: usize) -> Self {
        Self::new(max_frame)
            .with_max_fixture_bytes(max_frame)
            .with_max_decoded_alloc(max_frame)
    }

    #[inline]
    pub const fn max_frame(self) -> usize {
        self.max_frame
    }

    #[inline]
    pub const fn max_fixture_bytes(self) -> usize {
        self.max_fixture_bytes
    }

    #[inline]
    pub const fn max_rank(self) -> usize {
        self.max_rank
    }

    #[inline]
    pub const fn max_tensor_count(self) -> usize {
        self.max_tensor_count
    }

    #[inline]
    pub const fn max_nesting(self) -> usize {
        self.max_nesting
    }

    #[inline]
    pub const fn max_decoded_alloc(self) -> usize {
        self.max_decoded_alloc
    }

    #[inline]
    pub const fn with_max_fixture_bytes(mut self, max_fixture_bytes: usize) -> Self {
        self.max_fixture_bytes = max_fixture_bytes;
        self
    }

    #[inline]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank;
        self
    }

    #[inline]
    pub const fn with_max_decoded_alloc(mut self, max_decoded_alloc: usize) -> Self {
        self.max_decoded_alloc = max_decoded_alloc;
        self
    }
}

impl Default for ProtocolLimits {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Encodes `kind` and `payload` with the default 16 MiB frame ceiling.
pub fn encode_frame(kind: MessageKind, payload: &[u8]) -> Result<Vec<u8>, ValidationError> {
    encode_frame_with(kind, payload, ProtocolLimits::DEFAULT)
}

/// Encodes a frame, rejecting payloads that would exceed `limits.max_frame`.
pub fn encode_frame_with(
    kind: MessageKind,
    payload: &[u8],
    limits: ProtocolLimits,
) -> Result<Vec<u8>, ValidationError> {
    let inner = HEADER_AFTER_LENGTH
        .checked_add(payload.len())
        .ok_or_else(|| protocol_error("frame length overflow"))?;
    let total = LENGTH_BYTES
        .checked_add(inner)
        .ok_or_else(|| protocol_error("frame length overflow"))?;

    if total > limits.max_frame {
        return Err(protocol_error("frame exceeds max frame size"));
    }

    let inner_u32 = u32::try_from(inner).map_err(|_| protocol_error("frame length exceeds u32"))?;
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&inner_u32.to_le_bytes());
    frame.push(PROTOCOL_VERSION);
    frame.push(kind.as_u8());
    frame.extend_from_slice(payload);

    Ok(frame)
}

/// Decodes one complete frame. Trailing bytes and truncated buffers are errors.
pub fn decode_frame(bytes: &[u8]) -> Result<(MessageKind, &[u8]), ValidationError> {
    decode_frame_with(bytes, ProtocolLimits::DEFAULT)
}

/// Decodes one complete frame using `limits`.
pub fn decode_frame_with(
    bytes: &[u8],
    limits: ProtocolLimits,
) -> Result<(MessageKind, &[u8]), ValidationError> {
    if bytes.len() < LENGTH_BYTES {
        return Err(protocol_error("truncated frame length"));
    }
    if bytes.len() > limits.max_frame {
        return Err(protocol_error("frame exceeds max frame size"));
    }

    let inner =
        u32::from_le_bytes(bytes[..LENGTH_BYTES].try_into().expect("length prefix")) as usize;
    let total = LENGTH_BYTES
        .checked_add(inner)
        .ok_or_else(|| protocol_error("frame length overflow"))?;

    if total > limits.max_frame {
        return Err(protocol_error("declared length exceeds max frame size"));
    }
    if bytes.len() < total {
        return Err(protocol_error("truncated frame"));
    }
    if bytes.len() > total {
        return Err(protocol_error("trailing bytes after frame"));
    }
    if inner < HEADER_AFTER_LENGTH {
        return Err(protocol_error("frame missing version and kind"));
    }

    let version = bytes[LENGTH_BYTES];
    if version != PROTOCOL_VERSION {
        return Err(protocol_error("unknown protocol version"));
    }

    let kind = MessageKind::from_u8(bytes[LENGTH_BYTES + 1])
        .ok_or_else(|| protocol_error("unknown message kind"))?;

    Ok((kind, &bytes[LENGTH_BYTES + HEADER_AFTER_LENGTH..]))
}

/// Reads one frame with default limits using bounded exact reads.
pub fn read_frame(reader: &mut impl Read) -> Result<(MessageKind, Vec<u8>), ValidationError> {
    read_frame_with(reader, ProtocolLimits::DEFAULT)
}

/// Reads one frame: validate the declared length, then read exactly that many bytes.
pub fn read_frame_with(
    reader: &mut impl Read,
    limits: ProtocolLimits,
) -> Result<(MessageKind, Vec<u8>), ValidationError> {
    let mut prefix = [0u8; LENGTH_BYTES];
    reader
        .read_exact(&mut prefix)
        .map_err(|_| protocol_error("truncated frame length"))?;

    let inner = u32::from_le_bytes(prefix) as usize;
    let total = LENGTH_BYTES
        .checked_add(inner)
        .ok_or_else(|| protocol_error("frame length overflow"))?;

    if total > limits.max_frame {
        return Err(protocol_error("declared length exceeds max frame size"));
    }
    if inner < HEADER_AFTER_LENGTH {
        return Err(protocol_error("frame missing version and kind"));
    }

    let mut header = [0; HEADER_AFTER_LENGTH];
    reader
        .read_exact(&mut header)
        .map_err(|_| protocol_error("truncated frame header"))?;
    if header[0] != PROTOCOL_VERSION {
        return Err(protocol_error("unknown protocol version"));
    }

    let kind =
        MessageKind::from_u8(header[1]).ok_or_else(|| protocol_error("unknown message kind"))?;
    let size = inner - HEADER_AFTER_LENGTH;

    if size > limits.max_decoded_alloc() {
        return Err(protocol_error("payload exceeds decoded allocation limit"));
    }

    let mut payload = Vec::new();
    payload
        .try_reserve_exact(size)
        .map_err(|_| protocol_error("payload allocation failed"))?;
    payload.resize(size, 0);
    reader
        .read_exact(&mut payload)
        .map_err(|_| protocol_error("truncated frame"))?;

    Ok((kind, payload))
}

fn protocol_error(message: &'static str) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Parse, message)
}

#[cfg(test)]
mod tests;
