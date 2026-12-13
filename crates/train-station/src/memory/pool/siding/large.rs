//! Exact-size free list for payloads above the geometric class ceiling.
//!
//! A cached block is owned by one slot. `take_exact` Acquire-CASes that slot to
//! a reserved marker before it reads the header, so concurrent checkouts skip
//! the slot. Retire drops the `Box` only after that ownership take, and
//! only when the block is not published again. A checkout cannot observe a
//! block after that drop.

use std::iter;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::memory::headers::Block;
use crate::memory::pool::siding::{Bowl, ReadySlot, SLOT_COUNT, SLOT_MASK};
use crate::memory::{AllocationRequest, NumaLocation, Pool};
use crate::runtime::Device;

impl Pool {
    pub(super) fn ready_bowls(&self) -> impl Iterator<Item = &[AtomicPtr<Block>; SLOT_COUNT]> + '_ {
        self.classes
            .iter()
            .rev()
            .map(Bowl::slots)
            .chain(iter::once(self.large.slots()))
    }

    pub(super) fn take_exact(
        &self,
        request: &AllocationRequest,
        backend: Option<&Arc<dyn Device>>,
    ) -> Option<Box<Block>> {
        let slots = self.large.slots();
        let start = self.large.probe.fetch_add(1, Ordering::Relaxed);

        for probe in 0..SLOT_COUNT {
            let slot = &slots[(start.wrapping_add(probe)) & SLOT_MASK];
            let Some(entry) = ReadySlot::acquire(slot) else {
                continue;
            };

            let block = entry.block();
            let matches = self.exact_match(block, request);
            if matches && backend.is_none_or(|backend| block.compatible_backend(backend)) {
                let block = entry.take();
                self.accounts.release_cached(block.charge());
                return Some(block);
            }

            if (!self.accounts.permits_reuse() || (matches && !self.preserves_incompatible()))
                && block.ready_to_retire()
            {
                self.release_cached_and_retire(entry.take());
            }
        }

        None
    }

    pub(super) fn take_exact_local(
        &self,
        request: &AllocationRequest,
        preferred: NumaLocation,
    ) -> Option<Box<Block>> {
        let slots = self.large.slots();
        let start = self.large.probe.fetch_add(1, Ordering::Relaxed);
        let mut best: Option<Box<Block>> = None;

        for probe in 0..SLOT_COUNT {
            let slot = &slots[(start.wrapping_add(probe)) & SLOT_MASK];
            let Some(entry) = ReadySlot::acquire(slot) else {
                continue;
            };

            let block = entry.block();
            if self.exact_match(block, request) {
                let block = entry.take();
                let rejected = if best.as_ref().is_none_or(|candidate| {
                    block.placement().access_cost(preferred)
                        < candidate.placement().access_cost(preferred)
                }) {
                    best.replace(block)
                } else {
                    Some(block)
                };

                if let Some(block) = rejected
                    && self.publish_large(block)
                {
                    self.drain_excess_ready();
                }

                if best
                    .as_ref()
                    .is_some_and(|block| block.placement().access_cost(preferred) == 0)
                {
                    break;
                }
                continue;
            }

            if !self.accounts.permits_reuse() && block.ready_to_retire() {
                self.release_cached_and_retire(entry.take());
            }
        }

        if let Some(block) = &best {
            self.accounts.release_cached(block.charge());
        }

        best
    }

    pub(super) fn return_exact(&self, block: Box<Block>) {
        let charge = block.charge();
        if !self.accounts.try_reserve_cached(charge) {
            self.retire(block);
            return;
        }

        #[cfg(test)]
        self.pause_cached_return();

        if self.publish_large(block) {
            self.finish_cached_return(charge);
        }
    }

    fn exact_match(&self, block: &Block, request: &AllocationRequest) -> bool {
        block.capacity() == request.bytes
            && block.alignment() == request.alignment
            && block.device().id() == request.device.id()
            && block.kind() == request.kind
            && self.accounts.permits_reuse()
    }

    /// Publishes an already cache-charged block; reinsertion is not a client return.
    fn publish_large(&self, block: Box<Block>) -> bool {
        let charge = block.charge();
        let raw = Box::into_raw(block);
        let slots = self.large.slots();
        let start = self.large.probe.fetch_add(1, Ordering::Relaxed);

        for probe in 0..SLOT_COUNT {
            let slot = &slots[(start.wrapping_add(probe)) & SLOT_MASK];
            if !slot.load(Ordering::Relaxed).is_null() {
                continue;
            }

            if slot
                .compare_exchange(ptr::null_mut(), raw, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                return true;
            }
        }

        self.accounts.release_cached(charge);
        // SAFETY: no slot published `raw`. This thread still owns it.
        self.retire(unsafe { Box::from_raw(raw) });
        false
    }
}
