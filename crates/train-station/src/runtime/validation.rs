//! Validation-only controls for independently selected incumbent paths.

use crate::plan::scratch;
use crate::runtime::Runtime;

impl Runtime {
    /// Uses whole temporary buffers with the same compiled numeric schedule.
    #[doc(hidden)]
    pub fn without_planned_scratch<T>(&self, body: impl FnOnce() -> T) -> T {
        scratch::whole(body)
    }

    /// Bypasses this owner's analytical selection memo until return or unwind.
    #[doc(hidden)]
    pub fn without_selection_memo<T>(&self, body: impl FnOnce() -> T) -> T {
        self.inner.selection_memo.without(body)
    }

    /// Bypasses shell reuse on this thread until return or unwind, including nested scopes.
    #[doc(hidden)]
    pub fn without_shell_reuse<T>(&self, body: impl FnOnce() -> T) -> T {
        crate::execution::without_shell_reuse(body)
    }

    /// Uses pass-indexed reverse-mode bookkeeping until return or unwind.
    #[doc(hidden)]
    pub fn with_indexed_backward<T>(&self, body: impl FnOnce() -> T) -> T {
        crate::gradtrack::with_indexed_nodes(body)
    }

    /// Selects NCHW run packing for validation until return or unwind.
    #[doc(hidden)]
    pub fn with_nchw_run_packing<T>(&self, enabled: bool, body: impl FnOnce() -> T) -> T {
        crate::ops::with_nchw_run_packing(enabled, body)
    }

    /// Reads compatible measured records or explicitly captured analytical correctness fixtures
    /// for tracked calls, without replay, retuning or publishing timing evidence.
    #[doc(hidden)]
    pub fn with_tracked_tuning_lookup<T>(&self, body: impl FnOnce() -> T) -> T {
        self.inner.tuning.with_tracked_lookup(body)
    }

    /// Captures exact analytical schedules during untimed correctness setup.
    /// These bounded fixtures are private to this owner, never measured or exported.
    #[doc(hidden)]
    pub fn with_tuning_fixture_capture<T>(&self, body: impl FnOnce() -> T) -> T {
        self.inner.tuning.with_fixture_capture(body)
    }

    /// Exact analytical fixture hits, separate from measured tuning statistics.
    #[doc(hidden)]
    #[inline]
    pub fn tuning_fixture_hits(&self) -> u64 {
        self.inner.tuning.fixture_hits()
    }

    /// Overrides the elementwise team cutoff for an immutable validation request.
    #[doc(hidden)]
    pub fn with_elementwise_gate<T>(&self, threshold: usize, body: impl FnOnce() -> T) -> T {
        self.without_selection_memo(|| crate::kernel::with_elementwise_gate(threshold, body))
    }

    /// Selects the qualified native input packer for an immutable validation request.
    #[doc(hidden)]
    pub fn with_native_packing<T>(&self, body: impl FnOnce() -> T) -> T {
        crate::ops::with_native_packing(body)
    }

    /// Bypasses size-class take/rounding in an isolated validation runtime.
    #[doc(hidden)]
    pub fn use_direct_upstream(&self) {
        self.inner.pool.use_direct_upstream();
    }

    /// Freezes adaptive retention in an isolated validation runtime.
    #[doc(hidden)]
    pub fn freeze_memory_retention(&self) {
        self.inner.pool.freeze_retention();
    }
}
