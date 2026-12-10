//! The persistence error type and its stable failure categories.
use std::{error::Error, fmt, io};

use crate::TensorError;

/// Stable persistence error category; resource limits differ from malformed input.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum IoErrorKind {
    /// An operating-system or reader/writer failure (open, read, write, seek).
    Io,
    /// A Tensor-library failure while building or observing a tensor.
    Tensor,
    /// The document or archive is not well formed or violates its format.
    MalformedData,
    /// The format or codec version is not one this crate reads.
    UnsupportedVersion,
    /// The dtype, codec or encoding is unknown or not registered.
    UnsupportedCodec,
    /// The input is within the format but exceeds a configured resource limit.
    Limit,
    /// The data changed between passes, ended early or failed its digest check.
    Integrity,
    /// Replacing the destination file failed; the old file is kept.
    FileCommit,
    /// The file was replaced but the durability sync could not be confirmed.
    Durability,
}

/// Sendable, shareable persistence failure retaining underlying I/O or Tensor errors.
#[derive(Debug)]
pub struct IoError {
    kind: IoErrorKind,
    message: String,
    source: Option<Box<dyn Error + Send + Sync + 'static>>,
}

impl IoError {
    #[inline]
    /// Creates a classified failure with a message and no underlying source.
    pub fn new(kind: IoErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            source: None,
        }
    }

    #[inline]
    pub(in crate::io) fn malformed(message: impl Into<String>) -> Self {
        Self::new(IoErrorKind::MalformedData, message)
    }

    /// Classifies an underlying I/O/Tensor/application failure without losing its source.
    pub fn with_source(kind: IoErrorKind, source: impl Error + Send + Sync + 'static) -> Self {
        Self {
            kind,
            message: source.to_string(),
            source: Some(Box::new(source)),
        }
    }

    #[inline]
    /// Stable category of this persistence failure.
    pub const fn kind(&self) -> IoErrorKind {
        self.kind
    }
}

impl fmt::Display for IoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for IoError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn Error + 'static))
    }
}

impl From<io::Error> for IoError {
    fn from(error: io::Error) -> Self {
        Self::with_source(IoErrorKind::Io, error)
    }
}

impl From<TensorError> for IoError {
    fn from(error: TensorError) -> Self {
        Self::with_source(IoErrorKind::Tensor, error)
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<IoError>();
