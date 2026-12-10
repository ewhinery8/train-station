//! One slot per rank in a caller-owned array, written once by its rank before the join.

/// A raw handle to the first slot of an array that outlives the ranked work.
pub(super) struct Slots<T>(*mut T);

// A raw pointer is `Copy` for any `T`, which `#[derive(Clone, Copy)]` would not give.
impl<T> Clone for Slots<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Slots<T> {}

// SAFETY: the caller's array lives through the join; each rank writes its own element.
unsafe impl<T: Send> Send for Slots<T> {}
// SAFETY: disjoint rank slots, read only after join.
unsafe impl<T: Send> Sync for Slots<T> {}

impl<T> Slots<T> {
    /// Addresses the slots starting at `first`.
    #[inline]
    pub(super) fn new(first: *mut T) -> Self {
        Self(first)
    }

    /// Writes `value` to the slot of `rank`.
    #[inline]
    pub(super) fn write(&self, rank: usize, value: T) {
        // SAFETY: rank is a unique index in the caller's slot array, fixed by the granted team.
        unsafe {
            self.0.add(rank).write(value);
        }
    }
}
