//! Basic index grammar: integer, slice, ellipsis, and a new axis.

/// One term of [`Tensor::index`](crate::Tensor::index) or
/// [`Tensor::set_index_`](crate::Tensor::set_index_).
///
/// A [`Slice`](Self::Slice) uses NumPy half-open bounds. Omitted endpoints are
/// filled from `step`: a positive step starts at 0 and stops at the dimension
/// length; a negative step starts at the last element and stops before 0
/// (`-1` in the normalized coordinate). Negative endpoints count from the
/// length, then clamp into that same range. `step` must be nonzero. A negative
/// step alone does not repeat an index.
///
/// This is basic indexing. Boolean masks and integer-array gathers are separate operations:
/// [`Tensor::masked_select`](crate::Tensor::masked_select),
/// [`Tensor::index_select`](crate::Tensor::index_select) and
/// [`Tensor::gather`](crate::Tensor::gather).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum IndexSpec {
    /// Select one coordinate and drop that axis. Out of range is an error.
    Index(i64),
    /// Keep a strided range. `start` and `end` are omitted when `None`.
    Slice {
        /// Inclusive first coordinate, or the step-dependent default.
        start: Option<i64>,
        /// Exclusive endpoint, or the step-dependent default.
        end: Option<i64>,
        /// Nonzero signed distance between selected coordinates.
        step: i64,
    },
    /// Expand to full slices for every axis the other specs do not consume.
    /// At most one ellipsis is legal.
    Ellipsis,
    /// Insert a length-1 axis. It does not consume a parent axis.
    NewAxis,
}
