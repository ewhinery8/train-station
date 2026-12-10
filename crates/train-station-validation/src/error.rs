//! Validation harness error type: [`ValidationError`] and its [`ValidationErrorKind`].

use std::error::Error;
use std::fmt::{Display, Formatter};

use train_station::ErrorKind;

/// Classification of a [`ValidationError`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ValidationErrorKind {
    /// Catalog, fixture construction, or candidate invocation setup.
    Setup,
    /// Truncated, malformed, or unknown-version input.
    Parse,
    /// Bounded encode/decode, schema, or I/O failure.
    Codec,
    /// Child process, timeout, crash, or FFI failure.
    Process,
    /// Typed tensor operation failure (`ErrorKind`), distinct from process/setup.
    Operation,
}

impl ValidationErrorKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Parse => "parse",
            Self::Codec => "codec",
            Self::Process => "process",
            Self::Operation => "operation",
        }
    }

    #[inline]
    pub const fn is_operation(self) -> bool {
        matches!(self, Self::Operation)
    }
}

/// Owned sendable failure from harness setup, parsing, process, I/O, or FFI work.
#[derive(Clone, Debug)]
pub struct ValidationError {
    kind: ValidationErrorKind,
    message: String,
    operation_kind: Option<ErrorKind>,
    mutation_atomic: bool,
}

impl ValidationError {
    pub fn new(kind: ValidationErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            operation_kind: None,
            mutation_atomic: true,
        }
    }

    #[inline]
    pub(crate) fn setup(message: impl Into<String>) -> Self {
        Self::new(ValidationErrorKind::Setup, message)
    }

    #[inline]
    pub(crate) fn parse(message: impl Into<String>) -> Self {
        Self::new(ValidationErrorKind::Parse, message)
    }

    #[inline]
    pub(crate) fn codec(message: impl Into<String>) -> Self {
        Self::new(ValidationErrorKind::Codec, message)
    }

    #[inline]
    pub(crate) fn process(message: impl Into<String>) -> Self {
        Self::new(ValidationErrorKind::Process, message)
    }

    pub fn operation(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind: ValidationErrorKind::Operation,
            message: message.into(),
            operation_kind: Some(kind),
            mutation_atomic: true,
        }
    }

    #[inline]
    pub const fn with_mutation_atomic(mut self, atomic: bool) -> Self {
        self.mutation_atomic = atomic;
        self
    }

    #[inline]
    pub const fn kind(&self) -> ValidationErrorKind {
        self.kind
    }

    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }

    #[inline]
    pub const fn operation_kind(&self) -> Option<ErrorKind> {
        self.operation_kind
    }

    #[inline]
    pub const fn mutation_atomic(&self) -> bool {
        self.mutation_atomic
    }
}

impl Display for ValidationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for ValidationError {}

const fn assert_send<T: Send>() {}
const _: () = assert_send::<ValidationError>();
