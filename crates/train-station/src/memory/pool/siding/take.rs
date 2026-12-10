//! Acquire class blocks for unpreferred or preference-ranked ordered reuse.

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::memory::headers::Block;
use crate::memory::pool::siding::{
    Bowl, MAX_CLASS_SIZE, ReadySlot, SLOT_COUNT, SLOT_MASK, cache_class,
};
use crate::memory::{AllocationRequest, NumaLocation, Pool};
use crate::runtime::Device;

impl Pool {
    /// Selects the class return-hint experiment in an isolated validation pool.
    /// Disabled by default until B1–B5 compare completed warm and contended calls
    /// with instrumentation off. Change only between workloads, then warm again.
    /// Ranked NUMA lookup still searches for an observed-local block; the hint
    /// orders equal-cost candidates without claiming physical placement.
    #[cfg(feature = "validation")]
    #[doc(hidden)]
    pub fn set_most_recent_first_for_validation(&self, enabled: bool) {
        self.most_recent_first.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    fn lookup_order(&self, bowl: &Bowl) -> (usize, usize) {
        #[cfg(feature = "validation")]
        if self.most_recent_first.load(Ordering::Relaxed) {
            return (bowl.return_hint.load(Ordering::Relaxed), usize::MAX);
        }

        #[cfg(all(test, feature = "validation"))]
        crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
            counts.slot_rmws += 1
        });
        (bowl.probe.fetch_add(1, Ordering::Relaxed), 1)
    }

    /// Selects the bounded domain-restore experiment in an isolated validation pool.
    /// Disabled by default pending B1–B5 completed-work comparisons with the
    /// incumbent, including an all-host control. Hard limits and last-access
    /// ordering remain authoritative. Change only between measured workloads.
    #[cfg(feature = "validation")]
    #[doc(hidden)]
    pub fn set_preserve_incompatible_for_validation(&self, preserve: bool) {
        self.preserve_incompatible
            .store(preserve, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn preserves_incompatible(&self) -> bool {
        #[cfg(feature = "validation")]
        {
            self.preserve_incompatible.load(Ordering::Relaxed)
        }
        #[cfg(not(feature = "validation"))]
        {
            false
        }
    }

    pub(in crate::memory::pool) fn take(
        &self,
        request: &AllocationRequest,
        backend: Option<&Arc<dyn Device>>,
    ) -> Option<Box<Block>> {
        if request.bytes > MAX_CLASS_SIZE {
            return self.take_exact(request, backend);
        }

        let class = cache_class(request.bytes, request.alignment, self.accounts.waste())?;
        let bowl = &self.classes[class.index];
        let slots = bowl.slots();
        let (start, step) = self.lookup_order(bowl);

        for probe in 0..SLOT_COUNT {
            let slot = &slots[start.wrapping_add(probe.wrapping_mul(step)) & SLOT_MASK];
            #[cfg(all(test, feature = "validation"))]
            crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
                counts.take_scanned += 1
            });
            let Some(entry) = ReadySlot::acquire(slot) else {
                continue;
            };

            #[cfg(all(test, feature = "validation"))]
            crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
                counts.take_acquired += 1
            });

            let block = entry.block();
            // Cheap policy consult (no slot scan): residue after concurrent replace
            // is retired instead of reused. Transition drain lives in `set_policy`.
            if block.device().id() != request.device.id()
                || block.kind() != request.kind
                || backend.is_some_and(|backend| !block.compatible_backend(backend))
                || !self.accounts.permits_reuse()
            {
                // The guard restores a healthy mismatch to its reserved slot:
                // no new cache charge, client return, allocation or extra scan.
                if block.ready_to_retire()
                    && (!self.preserves_incompatible() || !self.accounts.permits_reuse())
                {
                    self.release_cached_and_retire(entry.take());
                }
                continue;
            }

            let block = entry.take();
            self.accounts.release_cached(block.charge());
            return Some(block);
        }

        None
    }

    /// Ranked probe for a concrete NUMA preference; unpreferred requests use `take`.
    pub(in crate::memory::pool) fn take_local(
        &self,
        request: &AllocationRequest,
        preferred: NumaLocation,
    ) -> Option<Box<Block>> {
        if request.bytes > MAX_CLASS_SIZE {
            return self.take_exact_local(request, preferred);
        }

        let class = cache_class(request.bytes, request.alignment, self.accounts.waste())?;
        let bowl = &self.classes[class.index];
        let slots = bowl.slots();
        let (start, step) = self.lookup_order(bowl);
        let mut best: Option<Box<Block>> = None;

        for probe in 0..SLOT_COUNT {
            let slot = &slots[start.wrapping_add(probe.wrapping_mul(step)) & SLOT_MASK];
            #[cfg(all(test, feature = "validation"))]
            crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
                counts.take_scanned += 1
            });
            let Some(entry) = ReadySlot::acquire(slot) else {
                continue;
            };

            #[cfg(all(test, feature = "validation"))]
            crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
                counts.take_acquired += 1
            });

            let block = entry.block();
            // Cheap policy consult (no slot scan): residue after concurrent replace
            // is retired instead of reused. Transition drain lives in `set_policy`.
            if block.device().id() != request.device.id()
                || block.kind() != request.kind
                || !self.accounts.permits_reuse()
            {
                if block.ready_to_retire()
                    && (!self.preserves_incompatible() || !self.accounts.permits_reuse())
                {
                    self.release_cached_and_retire(entry.take());
                }
                continue;
            }

            let block = entry.take();
            let block = if best.as_ref().is_none_or(|candidate| {
                block.placement().access_cost(preferred)
                    < candidate.placement().access_cost(preferred)
            }) {
                best.replace(block)
            } else {
                Some(block)
            };

            if let Some(block) = block {
                // Restore only a uniquely acquired header. No header is ever
                // inspected through an AtomicPtr load (which could be freed).
                let raw = Box::into_raw(block);
                #[cfg(all(test, feature = "validation"))]
                crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
                    counts.slot_rmws += 1
                });
                if slot
                    .compare_exchange(ptr::null_mut(), raw, Ordering::Release, Ordering::Relaxed)
                    .is_err()
                {
                    // SAFETY: failed CAS did not publish this unique pointer.
                    self.release_cached_and_retire(unsafe { Box::from_raw(raw) });
                }
            }

            if best
                .as_ref()
                .is_some_and(|block| block.placement().access_cost(preferred) == 0)
            {
                break;
            }
        }

        if let Some(block) = &best {
            self.accounts.release_cached(block.charge());
        }

        best
    }
}
