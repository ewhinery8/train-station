//! The error type returned by fallible tensor operations.

use std::error::Error;
use std::fmt::{Display, Formatter};

/// Error returned by fallible tensor operations, with an [`ErrorKind`] and a diagnostic message.
///
/// It owns its message and keeps no tensor or runtime alive, so it is `Send + Sync` and can
/// be returned across threads. [`Display`] prints `<kind> error: <message>`, for example
/// `shape error: add(): ...`; [`Self::message`] is the message alone. Match on [`Self::kind`]
/// to handle a class of failures.
#[derive(Clone, Debug)]
pub struct TensorError {
    kind: ErrorKind,
    message: String,
}

impl TensorError {
    /// Creates an error of the given kind with `message`.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    #[inline]
    pub(crate) fn gradient(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Gradient, message)
    }

    #[inline]
    pub(crate) fn catalog(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Catalog, message)
    }

    #[inline]
    pub(crate) fn shape(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Shape, message)
    }

    #[inline]
    pub(crate) fn index(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Index, message)
    }

    #[inline]
    pub(crate) fn layout(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Layout, message)
    }

    #[inline]
    pub(crate) fn allocation(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Allocation, message)
    }

    #[inline]
    pub(crate) fn device(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Device, message)
    }

    #[inline]
    pub(crate) fn execution(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Execution, message)
    }

    #[inline]
    /// Classification of this error.
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    #[inline]
    /// Diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Display for TensorError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{} error: {}", self.kind, self.message)
    }
}

impl Error for TensorError {}

/// Classification of a [`TensorError`].
///
/// New classifications may be added. Downstream matches need a wildcard arm:
///
/// ```
/// use train_station::ErrorKind;
///
/// let kind = ErrorKind::Shape;
/// let is_shape = match kind {
///     ErrorKind::Shape => true,
///     _ => false,
/// };
/// assert!(is_shape);
/// ```
///
/// Listing every current variant does not make a downstream match exhaustive:
///
/// ```compile_fail,E0004
/// use train_station::ErrorKind;
///
/// fn classify(kind: ErrorKind) -> &'static str {
///     match kind {
///         ErrorKind::Shape => "shape",
///         ErrorKind::Dtype => "dtype",
///         ErrorKind::Device => "device",
///         ErrorKind::Layout => "layout",
///         ErrorKind::Allocation => "allocation",
///         ErrorKind::Execution => "execution",
///         ErrorKind::Gradient => "gradient",
///         ErrorKind::Catalog => "catalog",
///         ErrorKind::Index => "index",
///         ErrorKind::Transfer => "transfer",
///     }
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Incompatible or invalid tensor shapes.
    Shape,
    /// Incompatible or invalid element types.
    Dtype,
    /// Incompatible or invalid device placement.
    Device,
    /// Incompatible or invalid memory layout.
    Layout,
    /// Storage could not be allocated.
    Allocation,
    /// Kernel or runtime execution failed.
    Execution,
    /// Gradient recording or backward failed.
    Gradient,
    /// Operation or type catalog lookup failed.
    Catalog,
    /// Index or axis was out of range.
    Index,
    /// A [`Transfer`](crate::Transfer) was refused: the tensor tracks gradients, or the
    /// destination runtime lacks its dtype or device.
    Transfer,
}

impl ErrorKind {
    /// Lowercase name of the classification, as [`Display`] prints it (for example `"shape"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shape => "shape",
            Self::Dtype => "dtype",
            Self::Device => "device",
            Self::Layout => "layout",
            Self::Allocation => "allocation",
            Self::Execution => "execution",
            Self::Gradient => "gradient",
            Self::Catalog => "catalog",
            Self::Index => "index",
            Self::Transfer => "transfer",
        }
    }
}

impl Display for ErrorKind {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<TensorError>();
