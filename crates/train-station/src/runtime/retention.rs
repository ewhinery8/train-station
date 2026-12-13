//! Owner-local retention: plan and packed caches, pool trimming and storage retry.

use std::cell::RefCell;

use crate::error::TensorError;
use crate::memory::packed::PackedCache;
use crate::memory::{MemoryPolicy, PackedCacheStats, Pool};
use crate::plan::{PlanCache, PlanCacheStats};
use crate::runtime::{Runtime, RuntimeBuilder};

impl Runtime {
    /// The memory policy in effect for the pool this runtime shares with its forks.
    #[inline]
    pub fn memory_policy(&self) -> MemoryPolicy {
        self.inner.pool.memory_policy()
    }

    /// Plan generation, lookup and retention counters of this runtime's plan cache.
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

    /// Counters of this runtime's cache of packed operand preparations. Byte counts are
    /// backing, not RSS.
    #[inline]
    pub fn packed_cache_stats(&self) -> PackedCacheStats {
        self.inner.packed_cache.borrow().stats()
    }

    /// Evicts this runtime's cached packed operand preparations; active readers keep theirs.
    #[inline]
    pub fn clear_packed_cache(&self) {
        self.inner.packed_cache.borrow_mut().clear();
    }

    #[inline]
    pub(crate) fn packed_cache(&self) -> &RefCell<PackedCache> {
        &self.inner.packed_cache
    }

    /// Releases cached pool blocks that are ready, and returns the backing bytes released
    /// (not RSS).
    ///
    /// Forks share the pool and see the effect. Blocks returned concurrently may remain cached,
    /// and blocks whose last access is still pending stay cached and charged until a later call
    /// observes completion. Releases of virtual memory or devices that cannot be confirmed stay
    /// charged until the pool is destroyed and produce bounded diagnostics, as do escaped device
    /// handles until their last owner releases them. Live checkouts, host reads, graph saves
    /// and submissions stay valid, and no device work is waited on.
    ///
    /// The pool never reclaims memory on a timer, so an idle process should call this
    /// periodically.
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
    /// Bounds the cache of packed operand preparations by entry count and rounded backing
    /// bytes. A zero in either bound disables retention. The default is 64 entries and 32 MiB.
    #[inline]
    #[must_use]
    pub fn packed_cache_limits(mut self, entries: usize, bytes: usize) -> Self {
        self.packed_cache_limit = (entries, bytes);
        self
    }
}
