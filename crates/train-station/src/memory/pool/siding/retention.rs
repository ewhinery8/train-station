//! Soft ready-retention target and the finite idle trim.
//!
//! The target is an estimate of recent demand. Hard cache and backing ceilings
//! stay authoritative. Retirement is only [`Pool::evict_slot`]: take exclusive
//! slot ownership, check last access, then use the existing retire path.

use std::sync::atomic::{AtomicPtr, Ordering};

use crate::memory::Pool;
use crate::memory::headers::Block;
use crate::memory::pool::siding::{CLASS_COUNT, SLOT_COUNT, SLOT_MASK, cache_class};

/// Ready slots in [`Pool::ready_bowls`] order: large classes, then the exact bowl.
pub(in crate::memory::pool) const READY_SLOTS: usize = (CLASS_COUNT + 1) * SLOT_COUNT;
pub(in crate::memory::pool) const SLOTS_PER_OPPORTUNITY: usize = 8;

impl Pool {
    /// Retires completed blocks of the size class that `bytes` rounds up to.
    ///
    /// A tuning session's private output blocks return to the ready cache, where a
    /// production loop would then cycle through them (a take starts at a rotating slot)
    /// and touch a larger working set than the one block it reused before. Live
    /// checkouts and pending last access are never touched.
    pub(crate) fn trim_class(&self, bytes: usize, alignment: usize) {
        let Some(class) = cache_class(bytes, alignment, self.accounts.waste()) else {
            return;
        };

        for slot in self.classes[class.index].slots() {
            self.evict_slot(slot);
        }
    }

    /// One nonblocking pass over the ready table. Pending last access keeps its
    /// slot and charge. Sums confirmed released backing only; failed VM releases
    /// leave their charge installed and are never retried.
    pub(crate) fn trim_ready(&self) -> usize {
        let mut retired = 0usize;

        for slots in self.ready_bowls() {
            for slot in slots {
                if let Some(charge) = self.evict_slot(slot) {
                    retired = retired.saturating_add(charge);
                }
            }
        }

        retired
    }

    /// A client return was retained. Recheck hard limits after publication;
    /// only client returns advance the return counter and maintenance gate.
    pub(in crate::memory::pool) fn finish_cached_return(&self, charge: usize) {
        // Slot publication, policy snapshots, cache reservation and the drain's
        // slot loads share the SeqCst order. If replacement misses a publication,
        // this check observes its new policy and drains the newly visible block.
        self.drain_excess_ready();
        if self.stats.note_return() {
            let live = self.accounts.requested_live_bytes();
            self.offer_maintenance(live, charge);
        }
    }

    pub(in crate::memory::pool) fn offer_maintenance(
        &self,
        sampled_live: usize,
        block_charge: usize,
    ) {
        self.revise_retention(sampled_live, block_charge);
        let inspected = self.contract_ready(block_charge);
        self.stats.note_maintenance(inspected as u64);
    }

    #[cfg(any(test, feature = "validation"))]
    pub(crate) fn freeze_retention(&self) {
        self.accounts.policy.freeze_retention();
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn retention_target(&self) -> usize {
        self.accounts.policy.snapshot().retention_target()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn retention_cursor(&self) -> usize {
        self.slot_cursor.load(Ordering::Relaxed)
    }

    fn revise_retention(&self, sampled_live: usize, block_charge: usize) {
        self.accounts.policy.revise_retention(retention_floor(
            usize::MAX,
            sampled_live,
            block_charge,
        ));
    }

    fn contract_ready(&self, block_charge: usize) -> usize {
        if self.accounts.cached_bytes() <= self.accounts.policy.snapshot().retention_target() {
            return 0;
        }

        let active_class = cache_class(block_charge, 64, self.accounts.waste())
            .map_or(CLASS_COUNT, |class| class.index);
        let start = self.slot_cursor.load(Ordering::Relaxed);
        let mut inspected = 0usize;

        while inspected < SLOTS_PER_OPPORTUNITY {
            let target = self.accounts.policy.snapshot().retention_target();
            if self.accounts.cached_bytes() <= target {
                break;
            }

            self.evict_slot(
                self.ready_slot(start.wrapping_add(inspected) % READY_SLOTS, active_class),
            );
            inspected += 1;
        }

        if inspected > 0 {
            self.slot_cursor.fetch_add(inspected, Ordering::Relaxed);
        }

        inspected
    }

    fn ready_slot(&self, index: usize, active_class: usize) -> &AtomicPtr<Block> {
        let bowl = index / SLOT_COUNT;
        let slot = index % SLOT_COUNT;
        let class = if bowl < CLASS_COUNT {
            CLASS_COUNT - 1 - bowl
        } else {
            CLASS_COUNT
        };
        let bowl = if class < CLASS_COUNT {
            &self.classes[class]
        } else {
            &self.large
        };

        // Active same-class traffic can move ready blocks out of the periodic
        // sweep's path. Follow its probe; stale classes keep their stable order.
        let start = if class == active_class {
            bowl.probe.load(Ordering::Relaxed)
        } else {
            0
        };

        &bowl.slots()[start.wrapping_add(slot) & SLOT_MASK]
    }
}

/// `min(cache_limit, 2 * max(sampled_live, block_charge))` with saturating `* 2`.
///
/// An estimate of demand, not a measured high-water mark.
#[inline]
pub(in crate::memory::pool) const fn retention_floor(
    cache_limit: usize,
    sampled_live: usize,
    block_charge: usize,
) -> usize {
    let demand = if sampled_live > block_charge {
        sampled_live
    } else {
        block_charge
    };
    let doubled = demand.saturating_mul(2);

    if doubled < cache_limit {
        doubled
    } else {
        cache_limit
    }
}

const _: () = assert!(READY_SLOTS == (81 + 1) * 32);
const _: () = assert!(SLOTS_PER_OPPORTUNITY == 8);
