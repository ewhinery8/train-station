//! One error type for the tutorial programs and their shared helpers.
use std::{error::Error, fmt, io};

use train_station::TensorError;
use train_station::io::IoError;

/// Which part of a checkpoint disagrees with the application that is asked to load it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Mismatch {
    /// The manifest format version is not the one this example writes.
    Version,
    /// A manifest field is missing, unparsable or differs from the application.
    Manifest,
    /// An expected entry name is missing or an unexpected one is present.
    EntryName,
    /// An entry shape differs from the model definition.
    EntryShape,
    /// An entry dtype differs from F32.
    EntryDtype,
    /// A parameter entry was saved without `requires_grad`, so it would not load trainable.
    EntryRequiresGrad,
    /// The checkpoint was not taken at the boundary this application resumes from.
    Boundary,
    /// A stored value lies outside the domain of the state it would become.
    Value,
}

/// Failure of a tutorial step.
#[derive(Debug)]
pub enum ExampleError {
    Tensor(TensorError),
    Persistence(IoError),
    File(io::Error),
    /// Unknown or unsupported command-line argument.
    Argument(String),
    /// A validated checkpoint disagrees with the application; nothing was modified.
    Checkpoint(Mismatch, String),
    /// A value the tutorial states did not hold.
    Check(String),
}

impl fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(formatter, "{error}"),
            Self::Persistence(error) => write!(formatter, "persistence error: {error}"),
            Self::File(error) => write!(formatter, "file error: {error}"),
            Self::Argument(message) => write!(formatter, "argument error: {message}"),
            Self::Checkpoint(mismatch, message) => {
                write!(formatter, "checkpoint rejected ({mismatch:?}): {message}")
            }
            Self::Check(message) => write!(formatter, "check failed: {message}"),
        }
    }
}

impl Error for ExampleError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            Self::Persistence(error) => Some(error),
            Self::File(error) => Some(error),
            Self::Argument(_) | Self::Checkpoint(..) | Self::Check(_) => None,
        }
    }
}

impl From<TensorError> for ExampleError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<IoError> for ExampleError {
    fn from(error: IoError) -> Self {
        Self::Persistence(error)
    }
}

impl From<io::Error> for ExampleError {
    fn from(error: io::Error) -> Self {
        Self::File(error)
    }
}

/// Fails with [`ExampleError::Check`] unless `condition` holds.
pub fn ensure(condition: bool, statement: &str) -> Result<(), ExampleError> {
    if condition {
        Ok(())
    } else {
        Err(ExampleError::Check(statement.to_owned()))
    }
}
