//! Ready-slot protocol for persistent [`Block`] headers.
//!
//! Child of [`super::Pool`] so slot swaps can see the pool's private fields.
//! A header can carry pending last access for ordered device reuse. Physical
//! eviction first proves that access has ended.
//!
//! Host miss route: `backing_layout` selects class-rounded (or exact) capacity,
//! validates/pads its layout, then asks the installed `HostAllocator` for a full
//! mapping extent. `checkout_fresh` reserves `mapping_bytes.unwrap_or(layout.size())`
//! before acquisition. A rounded charge exceeding the cap retries the exact
//! plan; a refused reservation acquires nothing. Acquisition failure drops the
//! reservation guard. Failed cleanup of a successful null-base mapping instead
//! keeps its charge installed, because release was not confirmed.
//!
//! Success installs that charge and transfers the original release facts into
//! the persistent block. A ready-cache hit reuses that block and its charge;
//! it does not reselect an allocator or reconstruct an origin. Empty checkouts
//! bypass this route without a header, reservation or upstream acquisition.
//! Retirement debits installed backing only after confirmed release; an
//! uncertain VM release is abandoned without retry and stays charged while the
//! pool lives. Final pool drop still drains the other ready headers.
//!
//! A third host allocator must replace planning, acquisition, `Block::charge`
//! and final release together with the owning-origin contract in `memory::vm`.
//! Preserve the existing warm path and measure header size and completed warm
//! calls before selecting a different representation or allocator default.

use std::alloc::Layout;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use crate::error::{ErrorKind, TensorError};
use crate::memory::headers::{Block, host_layout};
use crate::memory::policy::ReservationGuard;
use crate::memory::pool::{AllocationRequest, Pool, ScopedAllocation};
use crate::memory::storage::Allocation;
use crate::memory::vm::{HostAllocatorKind, observe_release};

mod classes;
mod large;
mod retention;
mod take;

#[cfg(test)]
mod tests;

pub(super) use classes::CLASS_COUNT;
use classes::{MAX_CLASS_SIZE, cache_class};

#[cfg(test)]
pub(super) use retention::{READY_SLOTS, SLOTS_PER_OPPORTUNITY, retention_floor};

const SLOT_COUNT: usize = 32;
const SLOT_MASK: usize = SLOT_COUNT - 1;

// Keep this failure distinct through TensorError so outer prelaunch recovery
// cannot discard optional ownership for a charge that exceeds the entire cap.
const IMPOSSIBLE_CHARGE: &str = "allocation charge exceeds backing limit";

// This address cannot be an aligned Block allocation. Readers skip it without
// waiting while its owner inspects the exclusively held header.
const RESERVED_SLOT: *mut Block = ptr::without_provenance_mut(1);

/// Exclusive slot inspection, with restoration even during unwinding. Keeping
/// the slot reserved prevents concurrent returns from displacing pending backing.
struct ReadySlot<'a> {
    slot: &'a AtomicPtr<Block>,
    block: Option<Box<Block>>,
}

impl<'a> ReadySlot<'a> {
    fn acquire(slot: &'a AtomicPtr<Block>) -> Option<Self> {
        let raw = slot.load(Ordering::SeqCst);
        if raw.is_null() || raw == RESERVED_SLOT {
            return None;
        }

        #[cfg(all(test, feature = "validation"))]
        tests::lookup_validation::record(|counts| counts.slot_rmws += 1);
        if slot
            .compare_exchange(raw, RESERVED_SLOT, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }

        // SAFETY: the successful Acquire CAS takes the Release-published Box.
        // Only this guard can inspect it or replace the reserved slot.
        let block = unsafe { Box::from_raw(raw) };

        Some(Self {
            slot,
            block: Some(block),
        })
    }

    #[inline]
    fn block(&self) -> &Block {
        self.block.as_deref().expect("occupied ready slot")
    }

    fn take(mut self) -> Box<Block> {
        self.block.take().expect("occupied ready slot")
    }
}

impl Drop for ReadySlot<'_> {
    fn drop(&mut self) {
        let raw = self.block.take().map_or(ptr::null_mut(), Box::into_raw);
        self.slot.store(raw, Ordering::Release);
    }
}

/// Cache-line-aligned array of atomic ready-block slots for one size class,
/// with a probe counter that spreads takes across the slots.
#[repr(C, align(64))]
pub(super) struct Bowl {
    slots: [AtomicPtr<Block>; SLOT_COUNT],
    probe: AtomicUsize,
    #[cfg(feature = "validation")]
    return_hint: AtomicUsize,
    #[cfg(feature = "validation")]
    _pad: [u8; 48],
    #[cfg(not(feature = "validation"))]
    _pad: [u8; 56],
}

impl Bowl {
    pub(super) const fn empty() -> Self {
        Self {
            slots: [const { AtomicPtr::new(ptr::null_mut()) }; SLOT_COUNT],
            probe: AtomicUsize::new(0),
            #[cfg(feature = "validation")]
            return_hint: AtomicUsize::new(0),
            #[cfg(feature = "validation")]
            _pad: [0; 48],
            #[cfg(not(feature = "validation"))]
            _pad: [0; 56],
        }
    }

    pub(super) fn slots(&self) -> &[AtomicPtr<Block>; SLOT_COUNT] {
        &self.slots
    }
}

impl Pool {
    /// Fresh host backing charge under this pool's class and allocator policy.
    /// A reused block can carry a larger original charge; retention rechecks it.
    pub(crate) fn checkout_charge(
        &self,
        request: &AllocationRequest,
    ) -> Result<usize, TensorError> {
        #[cfg(not(feature = "validation"))]
        let exact = false;
        #[cfg(feature = "validation")]
        let exact = self.direct_upstream.load(Ordering::Relaxed);
        let (_, layout, mapping_bytes) = self.backing_layout(request, exact)?;
        let charge = mapping_bytes.unwrap_or(layout.size());

        if !exact && charge > self.accounts.backing_limit() {
            let (_, layout, mapping_bytes) = self.backing_layout(request, true)?;
            return Ok(mapping_bytes.unwrap_or(layout.size()));
        }

        Ok(charge)
    }

    /// Whether releasing optional ownership can help this allocation failure.
    #[inline]
    pub(crate) fn can_retry_allocation(error: &TensorError) -> bool {
        error.kind() == ErrorKind::Allocation && !error.message().starts_with(IMPOSSIBLE_CHARGE)
    }

    fn backing_layout(
        &self,
        request: &AllocationRequest,
        exact: bool,
    ) -> Result<(usize, Layout, Option<usize>), TensorError> {
        let (bytes, alignment) = if exact {
            (request.bytes, request.alignment)
        } else {
            self.prepared(request)
        };
        let layout = host_layout(bytes, alignment)?;
        Ok((bytes, layout, self.allocator.mapping_bytes(layout)?))
    }

    pub(super) fn prepared(&self, request: &AllocationRequest) -> (usize, usize) {
        match cache_class(request.bytes, request.alignment, self.accounts.waste()) {
            Some(class) => (class.bytes, class.alignment),
            None => (request.bytes, request.alignment),
        }
    }

    /// Retires ready blocks until cached and installed fit the published limits,
    /// or until no completed block can be acquired. Live checkouts and pending
    /// last access are never touched.
    pub(super) fn drain_excess_ready(&self) {
        loop {
            let policy = self.accounts.policy.snapshot().policy();
            let over_cache = self.accounts.cached_bytes() > policy.cache_limit();
            let over_backing = self.accounts.installed() > policy.backing_limit();

            if !over_cache && !over_backing {
                return;
            }

            if self.accounts.cached_bytes() == 0 {
                // Only live usage remains over backing; it stays valid.
                return;
            }

            let mut evicted = false;
            for slots in self.ready_bowls() {
                for slot in slots {
                    if self.evict_slot(slot).is_some() {
                        evicted = true;
                        let policy = self.accounts.policy.snapshot().policy();

                        if self.accounts.cached_bytes() <= policy.cache_limit()
                            && self.accounts.installed() <= policy.backing_limit()
                        {
                            return;
                        }

                        if self.accounts.cached_bytes() == 0 {
                            return;
                        }
                    }
                }
            }

            if !evicted {
                return;
            }
        }
    }

    /// Returns a uniquely owned header to the ready cache, or retires it.
    ///
    /// The same `Box<Block>` is published without allocating a fresh header.
    pub(crate) fn try_return(&self, block: Box<Block>) {
        let capacity = block.capacity();
        let Some(class) = cache_class(capacity, block.alignment(), self.accounts.waste()) else {
            if capacity > MAX_CLASS_SIZE {
                self.return_exact(block);
            } else {
                self.retire(block);
            }
            return;
        };

        // Request rounding selects a bin; exact backing must already meet its guarantees.
        if capacity < class.bytes || block.alignment() < class.alignment {
            self.retire(block);
            return;
        }

        let charge = block.charge();
        if !self.accounts.try_reserve_cached(charge) {
            self.retire(block);
            return;
        }

        #[cfg(test)]
        self.pause_cached_return();

        let raw = Box::into_raw(block);
        let bowl = &self.classes[class.index];
        let slots = bowl.slots();
        #[cfg(all(test, feature = "validation"))]
        tests::lookup_validation::record(|counts| counts.slot_rmws += 1);
        let start = bowl.probe.fetch_add(1, Ordering::Relaxed);

        for probe in 0..SLOT_COUNT {
            let index = (start.wrapping_add(probe)) & SLOT_MASK;
            let slot = &slots[index];
            #[cfg(all(test, feature = "validation"))]
            tests::lookup_validation::record(|counts| counts.return_scanned += 1);

            if !slot.load(Ordering::Relaxed).is_null() {
                continue;
            }

            #[cfg(all(test, feature = "validation"))]
            tests::lookup_validation::record(|counts| counts.slot_rmws += 1);
            if slot
                .compare_exchange(ptr::null_mut(), raw, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                #[cfg(feature = "validation")]
                if self.most_recent_first.load(Ordering::Relaxed) {
                    // Only a search hint: the slot's Acquire CAS still owns the header.
                    bowl.return_hint.store(index, Ordering::Relaxed);
                }

                self.finish_cached_return(charge);
                return;
            }
        }

        self.accounts.release_cached(charge);
        // SAFETY: every CAS failed; the pointer was never published; we still own `raw`.
        let block = unsafe { Box::from_raw(raw) };
        self.retire(block);
    }

    /// Confirmed released charge of the block this call uniquely acquired.
    ///
    /// Pending or concurrently inspected slots keep their backing and charge.
    pub(super) fn evict_slot(&self, slot: &AtomicPtr<Block>) -> Option<usize> {
        let entry = ReadySlot::acquire(slot)?;
        if !entry.block().ready_to_retire() {
            return None;
        }
        let block = entry.take();
        self.stats.note_eviction();
        Some(self.release_cached_and_retire(block))
    }

    pub(super) fn checkout_fresh(
        self: &Arc<Self>,
        request: &AllocationRequest,
        exact: bool,
    ) -> Result<ScopedAllocation<'_>, TensorError> {
        let (bytes, layout, mapping_bytes) = self.backing_layout(request, exact)?;
        let charge = mapping_bytes.unwrap_or(layout.size());

        if !exact && charge > self.accounts.backing_limit() {
            return self.checkout_fresh(request, true);
        }

        let mut guard = match self.reserve_backing(charge) {
            Err(error) if !exact && !Self::can_retry_allocation(&error) => {
                // The policy contracted after class selection. Retry exact once.
                return self.checkout_fresh(request, true);
            }
            result => result?,
        };

        #[cfg(test)]
        self.accounts.injected_failure()?;

        let block = if mapping_bytes.is_some() {
            let (block, released) = observe_release((ptr::null(), charge), || {
                Block::allocate_backing((layout, mapping_bytes), bytes, request.device)
            });

            if !released {
                // A successful null-base map could not be used as Rust storage
                // and its cleanup failed. Its reservation cannot be refunded.
                self.accounts.publish_installed(guard.bytes());
                guard.disarm();
            }

            block
        } else {
            Block::allocate_backing((layout, mapping_bytes), bytes, request.device)
        };

        let mut block = block?;
        // Field stores and atomics do not unwind: publish, then disarm.
        self.accounts.publish_installed(guard.bytes());
        self.stats.note_header_alloc();
        block.note_requested(request.bytes);
        let allocation = ScopedAllocation::new(Allocation::from_block(block), self);
        self.accounts.note_requested(request.bytes);
        self.stats.note_upstream();
        guard.disarm();
        Ok(allocation)
    }

    pub(super) fn reserve_backing(
        &self,
        bytes: usize,
    ) -> Result<ReservationGuard<'_>, TensorError> {
        if bytes > self.accounts.backing_limit() {
            return Err(self.backing_refusal(bytes));
        }
        if let Some(guard) = self.accounts.try_arm(bytes) {
            return Ok(guard);
        }

        for slots in self.ready_bowls() {
            for slot in slots {
                if slot.load(Ordering::Relaxed).is_null() {
                    continue;
                }

                if bytes > self.accounts.backing_limit() {
                    return Err(self.backing_refusal(bytes));
                }

                if self.evict_slot(slot).is_some()
                    && let Some(guard) = self.accounts.try_arm(bytes)
                {
                    return Ok(guard);
                }
            }
        }

        Err(self.backing_refusal(bytes))
    }

    fn backing_refusal(&self, bytes: usize) -> TensorError {
        let stats = self.accounts.stats();
        let limit = self.memory_policy().backing_limit();
        let reason = if bytes > limit {
            IMPOSSIBLE_CHARGE
        } else {
            "backing limit exceeded"
        };

        TensorError::allocation(format!(
            "{reason}: requested {bytes} bytes, charged {} bytes, limit {limit} bytes; adjust with Runtime::set_memory_policy",
            stats.backing_charge()
        ))
    }

    pub(super) fn retire(&self, block: Box<Block>) -> usize {
        let charge = block.charge();
        let device_release = block.observe_device_release();

        if let Some(observation) = device_release {
            drop(block);
            self.stats.note_header_destroy();

            // The final backing owner debits this charge, including when handle
            // clones survive this header. Only this block's confirmation counts.
            return if observation.is_confirmed() {
                charge
            } else {
                0
            };
        }

        let released = if matches!(
            self.allocator.kind(),
            HostAllocatorKind::VirtualMemory { min_bytes } if charge >= min_bytes
        ) {
            observe_release((block.as_ptr(), charge), || drop(block)).1
        } else {
            drop(block);
            true
        };

        self.stats.note_header_destroy();
        if released {
            self.accounts.release_installed(charge);
            charge
        } else {
            // An uncertain extent is no longer reusable, but remains charged
            // until this pool dies. Retrying could unmap a later allocation.
            0
        }
    }

    fn release_cached_and_retire(&self, block: Box<Block>) -> usize {
        self.accounts.release_cached(block.charge());
        self.retire(block)
    }

    #[cfg(test)]
    pub(in crate::memory) fn arm_alloc_failure(&self) {
        self.accounts.arm_alloc_failure();
    }

    #[cfg(test)]
    pub(super) fn arm_panic_after_reserve(&self) {
        self.accounts.arm_panic_after_reserve();
    }

    #[cfg(test)]
    pub(super) fn probe_reservation(&self, bytes: usize) -> Result<(), TensorError> {
        drop(self.reserve_backing(bytes)?);
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for slots in self.ready_bowls() {
            for slot in slots {
                let raw = slot.swap(ptr::null_mut(), Ordering::Acquire);
                if raw.is_null() {
                    continue;
                }

                // SAFETY: last `Arc` is gone, so checkout/return cannot run. `swap` takes
                // unique ownership of any remaining published block. VM release
                // errors are reported without interrupting this drain.
                drop(unsafe { Box::from_raw(raw) });
            }
        }
    }
}

#[cfg(test)]
pub(super) fn class_geometry() -> (usize, usize, usize) {
    (
        CLASS_COUNT,
        std::mem::size_of::<Bowl>(),
        std::mem::offset_of!(Bowl, probe),
    )
}
