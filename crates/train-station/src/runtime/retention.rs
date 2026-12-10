//! Owner-local retention: plan and packed caches, pool trimming and storage retry.

use std::cell::RefCell;

use crate::error::TensorError;
use crate::memory::packed::PackedCache;
use crate::memory::{MemoryPolicy, PackedCacheStats, Pool};
use crate::plan::{PlanCache, PlanCacheStats};
use crate::runtime::{Runtime, RuntimeBuilder};

impl Runtime {
    /// Effective backing, ready-cache and retention policy shared by this pool's owners.
    #[inline]
    pub fn memory_policy(&self) -> MemoryPolicy {
        self.inner.pool.memory_policy()
    }

    /// Owner-local plan generation, lookup and retention accounting.
    #[inline]
    pub fn plan_cache_stats(&self) -> PlanCacheStats {
        self.inner.plan_cache.borrow().stats()
    }

    #[inline]
    pub(crate) fn plan_cache(&self) -> &RefCell<PlanCache> {
        &self.inner.plan_cache
    }

    #[inline]
    pub(crate) fn preferred_numa(&self) -> Option<u32> {
        let _hardware = self.cpu_hardware();
        self.inner.registration.preferred_numa.get()
    }

    /// Current owner-local optional packed retention. Counts are backing, not RSS.
    #[inline]
    pub fn packed_cache_stats(&self) -> PackedCacheStats {
        self.inner.packed_cache.borrow().stats()
    }

    /// Evicts this owner's optional packs; active readers keep their leases.
    #[inline]
    pub fn clear_packed_cache(&self) {
        self.inner.packed_cache.borrow_mut().clear();
    }

    #[inline]
    pub(crate) fn packed_cache(&self) -> &RefCell<PackedCache> {
        &self.inner.packed_cache
    }

    /// Finite pass over current cached slots. Returns confirmed released backing
    /// charge (not RSS, not a global-counter delta). Unconfirmed VM/device releases remain
    /// charged until pool destruction and produce bounded diagnostics. Escaped device handles
    /// keep their backing charged until successful last-owner release. Forks share the effect.
    /// Concurrent returns may leave new ready blocks; pending last-access blocks
    /// remain cached and charged until a later pass observes completion.
    /// Live checkouts, host reads, graph saves, and submissions stay valid. No
    /// device-work sync. No wall-clock reclamation without library calls: idle
    /// processes call `trim_memory`.
    #[inline]
    pub fn trim_memory(&self) -> usize {
        self.inner.pool.trim_ready()
    }

    /// Owner-local prelaunch allocation boundary. A failed attempt must drop all
    /// provisional bindings before returning; numeric work never belongs here.
    /// Allocation pressure retires terminal submissions and optional packs before
    /// one retry. Charges above the entire backing cap skip recovery. Pending
    /// work is never waited on for this recovery.
    #[inline]
    pub(crate) fn retry_storage<T>(
        &self,
        mut bind: impl FnMut() -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        match bind() {
            Err(error) if Pool::can_retry_allocation(&error) => {
                let retired = self.reclaim_submissions();
                let released = self.release_optional();
                if retired || released {
                    bind()
                } else {
                    Err(error)
                }
            }
            result => result,
        }
    }

    /// After a failed required reservation, drops this owner's optional packed
    /// ownership once. True means a retry may now succeed. Active readers keep
    /// their leases, and an owner with nothing retained gains nothing by retrying.
    #[inline]
    pub(crate) fn reclaim_optional(&self, error: &TensorError) -> bool {
        Pool::can_retry_allocation(error) && self.release_optional()
    }

    #[cold]
    fn release_optional(&self) -> bool {
        let mut cache = self.inner.packed_cache.borrow_mut();
        if !cache.has_retained() {
            return false;
        }
        cache.clear();
        cache.note_retry();
        true
    }

    /// Conservative class-rounding bound for opaque declared scratch. Releasing
    /// optional ownership is allowed; numeric work is never replayed. The real
    /// pool checkouts remain authoritative under concurrent owners.
    pub(crate) fn check_optional_scratch(&self, bytes: u64) -> Result<(), TensorError> {
        if bytes != 0 && self.inner.packed_cache.borrow().has_retained() {
            let bound = usize::try_from(bytes.saturating_mul(2)).unwrap_or(usize::MAX);
            // This is a conservative estimate, not one indivisible allocation.
            // Clearing packs removes the probe, so even an over-cap bound retries.
            self.pool().check_capacity(bound).map_err(|_| {
                TensorError::allocation("optional scratch exceeds available backing")
            })?;
        }
        Ok(())
    }
}

impl RuntimeBuilder {
    /// Bounds optional immutable CPU preparations by entry count and actual
    /// rounded backing bytes. Either zero disables retention. Default:64/32MiB.
    #[inline]
    #[must_use]
    pub fn packed_cache_limits(mut self, entries: usize, bytes: usize) -> Self {
        self.packed_cache_limit = (entries, bytes);
        self
    }
}
