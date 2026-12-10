//! Scoped owner-local dispatch diagnostics, disabled cheaply by default.

use std::cell::Cell;

use crate::kernel::SelectedPath;
use crate::runtime::Runtime;

struct Restore<'a> {
    limit: &'a Cell<usize>,
    previous: usize,
}

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        self.limit.set(self.previous);
    }
}

impl Runtime {
    /// Recorded kernel schedules since the last clear, in dispatch order.
    /// Empty unless capture was enabled by the builder or a scoped callback.
    pub fn selected_paths(&self) -> Vec<SelectedPath> {
        self.inner.selected_paths.borrow().clone()
    }

    /// Clears recorded schedules and the truncation flag, preserving the capture limit.
    pub fn clear_selected_paths(&self) {
        self.inner.selected_paths.borrow_mut().clear();
        self.inner.dispatch_trace_truncated.set(false);
    }

    /// Whether enabled tracing dropped entries after reaching its configured limit.
    #[inline]
    pub fn dispatch_trace_truncated(&self) -> bool {
        self.inner.dispatch_trace_truncated.get()
    }

    /// Overrides this owner's capture limit for `body`, then restores it.
    ///
    /// This does not enter a runtime domain or clear existing records. Clones
    /// share the scope; forks snapshot its active limit independently. Nested
    /// scopes and unwinding restore the prior limit. Deferred work is captured
    /// only if executed inside the callback; zero disables capture.
    #[inline]
    pub fn with_dispatch_trace<T>(&self, entries: usize, body: impl FnOnce() -> T) -> T {
        let limit = &self.inner.dispatch_trace_limit;
        let _restore = Restore {
            limit,
            previous: limit.replace(entries),
        };
        body()
    }

    #[inline]
    pub(crate) fn record_selected_path(&self, capture: impl FnOnce() -> SelectedPath) {
        let limit = self.inner.dispatch_trace_limit.get();
        // A tuning trial replays work that was already recorded when it ran for real.
        if limit == 0 || self.inner.tuning.is_busy() {
            return;
        }

        let mut paths = self.inner.selected_paths.borrow_mut();
        if paths.len() >= limit {
            self.inner.dispatch_trace_truncated.set(true);
        } else {
            paths.push(capture());
        }
    }
}

#[cfg(test)]
mod tests;
