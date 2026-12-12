//! The persistence error type and its failure categories.
use std::{error::Error, fmt, io};

use crate::TensorError;

/// Category of an [`IoError`]. Exceeding a resource limit is distinct from malformed input.
///
/// New categories may be added, so matches need a wildcard arm.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum IoErrorKind {
    /// An operating-system or reader/writer failure (open, read, write, seek).
    Io,
    /// A [`TensorError`] while building or observing a tensor, such as a tensor that is not on
    /// a host device.
    Tensor,
    /// The document or archive is not well formed or violates its format.
    MalformedData,
    /// The format or codec version is not one this crate reads.
    UnsupportedVersion,
    /// The dtype, codec or encoding is unknown or not registered.
    UnsupportedCodec,
    /// The input is valid but exceeds a configured resource limit.
    Limit,
    /// The source changed during a load, ended early or failed its digest check.
    Integrity,
    /// Replacing the destination file failed; the old file is kept.
    FileCommit,
    /// The file was replaced but the sync requested by
    /// [`Durability::Sync`](crate::io::Durability::Sync) could not be confirmed.
    Durability,
}

/// Persistence failure that keeps its underlying I/O or tensor error as its
/// [`source`](std::error::Error::source). It is `Send + Sync`.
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

    /// Classifies an underlying failure as `kind`, keeping it as the error's source. The message
    /// is the source's display text.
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
