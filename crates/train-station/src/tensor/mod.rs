//! The [`Tensor`] handle and its companion types: builders, iteration, layouts, slicing and
//! cross-thread [`Transfer`].

mod apply;
mod construct;
mod device;
mod format;
mod handle;
mod host_mut;
mod iteration;
mod observe;
pub(crate) mod scalar_methods;
pub(crate) mod scalar_rhs;
mod streaming;
mod sum_to;
mod views;

pub use crate::layout::{Layout, SliceRange};
pub use crate::transfer::Transfer;
pub use handle::Tensor;
pub use iteration::{TensorAxisIterator, TensorItem, TensorIterator, TensorIteratorExt};
pub use observe::HostRead;
pub use scalar_rhs::ScalarRhs;
pub use streaming::{LogicalElements, TensorBuilder};

pub(crate) use construct::initialize_empty_fallback;
pub(crate) use handle::rebind;

#[cfg(test)]
mod tests;

/// One reduction or normalization axis and an optional computation dtype.
///
/// Negative axes count from the end.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AxisOptions {
    /// Axis index before negative-index normalization.
    pub dim: isize,
    /// Explicit computation dtype, or the operation's default when absent.
    pub dtype: Option<crate::dtype::DtypeIdentity>,
}

impl AxisOptions {
    #[inline]
    /// Selects an axis with the operation's default computation dtype.
    pub const fn new(dim: isize) -> Self {
        Self { dim, dtype: None }
    }

    #[inline]
    /// Overrides the operation's computation dtype.
    pub fn with_dtype(mut self, dtype: &crate::dtype::Dtype) -> Self {
        self.dtype = Some(dtype.identity());
        self
    }

    #[inline]
    /// Selected axis before negative-index normalization.
    pub const fn dim(self) -> isize {
        self.dim
    }

    #[inline]
    /// Explicit computation dtype, if supplied.
    pub const fn dtype(self) -> Option<crate::dtype::DtypeIdentity> {
        self.dtype
    }

    /// Encodes the axis as a little-endian `i64`, followed by the dtype identity when one is set.
    pub fn encode(self) -> Vec<u8> {
        let dtype_bytes = self
            .dtype
            .map_or(0, |dtype| 2 + dtype.name.len() + dtype.version.len());
        let mut bytes = Vec::with_capacity(8 + dtype_bytes);
        bytes.extend((self.dim as i64).to_le_bytes());
        crate::ops::sum::encode_dtype(self.dtype, &mut bytes);

        bytes
    }

    /// Decodes bytes produced by [`Self::encode`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the bytes are truncated,
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if the axis does not fit this platform's
    /// `isize`, [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unknown dtype.
    pub fn decode(bytes: &[u8]) -> Result<Self, crate::TensorError> {
        let Some(word) = bytes.get(..8) else {
            return Err(crate::TensorError::new(
                crate::ErrorKind::Shape,
                "axis attributes are truncated",
            ));
        };

        let word = i64::from_le_bytes(word.try_into().expect("eight-byte axis word"));
        let dim = isize::try_from(word).map_err(|_| {
            crate::TensorError::new(crate::ErrorKind::Index, "axis does not fit this platform")
        })?;

        Ok(Self {
            dim,
            dtype: crate::ops::sum::decode_dtype(&bytes[8..])?,
        })
    }
}
