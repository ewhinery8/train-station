//! Half-open range along one axis.

/// Half-open range `[start, end)` along one axis, with step 1.
///
/// Pass it to [`Tensor::slice`](crate::Tensor::slice).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SliceRange {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl SliceRange {
    #[inline]
    /// Describes half-open bounds; the consuming view validates their order and extent.
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    #[inline]
    /// Inclusive starting index.
    pub const fn start(self) -> usize {
        self.start
    }

    #[inline]
    /// Exclusive ending index.
    pub const fn end(self) -> usize {
        self.end
    }

    #[inline]
    /// Replaces the inclusive starting index.
    pub const fn with_start(mut self, start: usize) -> Self {
        self.start = start;
        self
    }

    #[inline]
    /// Replaces the exclusive ending index.
    pub const fn with_end(mut self, end: usize) -> Self {
        self.end = end;
        self
    }
}
