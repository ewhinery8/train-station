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
    /// Kernel schedules recorded since the last clear, in dispatch order.
    ///
    /// Empty unless tracing was enabled with
    /// [`RuntimeBuilder::dispatch_trace_limit`](crate::RuntimeBuilder::dispatch_trace_limit) or
    /// [`Self::with_dispatch_trace`].
    pub fn selected_paths(&self) -> Vec<SelectedPath> {
        self.inner.selected_paths.borrow().clone()
    }

    /// Clears the recorded schedules and the truncation flag; the trace limit is unchanged.
    pub fn clear_selected_paths(&self) {
        self.inner.selected_paths.borrow_mut().clear();
        self.inner.dispatch_trace_truncated.set(false);
    }

    /// Whether tracing dropped entries after reaching its limit.
    #[inline]
    pub fn dispatch_trace_truncated(&self) -> bool {
        self.inner.dispatch_trace_truncated.get()
    }

    /// Runs `body` with this runtime's trace limit set to `entries`, then restores the previous
    /// limit; zero disables tracing.
    ///
    /// This does not enter the runtime or clear existing records. Clones share the scope,
    /// while forks keep the limit that was active when they were created. Nested scopes and
    /// unwinding restore the prior limit. Deferred work is recorded only if it executes inside
    /// `body`.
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
