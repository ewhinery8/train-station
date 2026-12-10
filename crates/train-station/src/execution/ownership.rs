//! Explicit observer, dependency-edge and saved-data accounting for fusion.
use std::cell::Cell;

/// Eight bytes per heap Value. Saturated counters become permanent boundaries.
#[derive(Debug)]
pub(super) struct Ownership(Cell<u64>);
impl Ownership {
    const COUNT: u64 = (1 << 31) - 1;
    const USE: u64 = 1 << 31;
    const PIN: u64 = 1 << 63;

    #[inline]
    pub(super) const fn new() -> Self {
        Self(Cell::new(0))
    }

    #[inline]
    pub(super) fn add_handle(&self) {
        let word = self.0.get();
        if word & Self::COUNT != Self::COUNT {
            self.0.set(word + 1);
        }
    }

    #[inline]
    pub(super) fn remove_handle(&self) {
        let word = self.0.get();
        if word & Self::COUNT != Self::COUNT {
            self.0.set(word - 1);
        }
    }

    #[inline]
    pub(super) fn add_use(&self) {
        let word = self.0.get();
        if (word >> 31) & Self::COUNT != Self::COUNT {
            self.0.set(word + Self::USE);
        }
    }

    #[inline]
    pub(super) fn pin(&self) {
        self.0.set(self.0.get() | Self::PIN);
    }

    #[inline]
    pub(super) const fn is_private(&self) -> bool {
        self.0.get() == Self::USE
    }
}
