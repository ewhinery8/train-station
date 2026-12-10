use std::cell::Cell;

std::thread_local! {
    static IN_DRIVER: Cell<bool> = const { Cell::new(false) };
    static PREPARATIONS: Cell<usize> = const { Cell::new(0) };
}

/// Counts classification inside a driver, after configuration proposal enumeration.
#[derive(Debug)]
pub(in crate::ops::shared) struct DriverStage(bool);

impl DriverStage {
    pub(in crate::ops::shared) fn enter() -> Self {
        Self(IN_DRIVER.replace(true))
    }
}

impl Drop for DriverStage {
    fn drop(&mut self) {
        IN_DRIVER.set(self.0);
    }
}

pub(super) fn note() {
    if IN_DRIVER.get() {
        PREPARATIONS.set(PREPARATIONS.get() + 1);
    }
}

#[inline]
pub(in crate::ops::shared) fn count() -> usize {
    PREPARATIONS.get()
}
