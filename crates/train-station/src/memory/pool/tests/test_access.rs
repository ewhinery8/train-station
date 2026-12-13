//! Test-only read accessors for pool limits and counters.

use crate::memory::pool::Pool;

impl Pool {
    #[inline]
    pub(crate) fn backing_limit(&self) -> usize {
        self.accounts.backing_limit()
    }

    #[inline]
    pub(crate) fn cache_limit(&self) -> usize {
        self.accounts.cache_limit()
    }

    #[inline]
    pub(crate) fn cached_bytes(&self) -> usize {
        self.memory_stats().cached_charge()
    }

    #[inline]
    pub(crate) fn take_count(&self) -> u64 {
        self.diagnostics().takes
    }

    #[inline]
    pub(crate) fn return_count(&self) -> u64 {
        self.diagnostics().returns
    }

    #[inline]
    pub(crate) fn upstream_count(&self) -> u64 {
        self.diagnostics().upstream
    }
}
