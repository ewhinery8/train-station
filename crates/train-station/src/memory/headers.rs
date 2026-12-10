//! Persistent allocation headers: one `Box<Block>` through unique/ready/published.

use std::alloc::{self, Layout as AllocLayout};
#[cfg(test)]
use std::cell::Cell;
use std::mem;
use std::ptr::NonNull;
use std::sync::{Arc, Weak};

use crate::error::TensorError;
use crate::memory::pool::Pool;
use crate::memory::vm::Mapping;
use crate::memory::{AllocationPlacement, NumaLocation};
use crate::runtime::{AllocationHandle, Device, DeviceInstance, MemoryKind, StreamId, Submission};

#[cfg(test)]
thread_local! {
    static LIVE_HEADERS: Cell<i64> = const { Cell::new(0) };
}

// Field order drops the handle while the registering backend is still alive.
// The handle's DeviceMemory owner retains the issuing context independently;
// its last-owner destructor, never Device::deallocate, physically releases it.
struct ForeignBacking {
    handle: AllocationHandle,
    backend: Arc<dyn Device>,
}

// One frame can be reused independently of runtime launch admission. Keep its
// history flat and apply backpressure before admitting the 65th outstanding use.
const MAX_RETIREMENTS: usize = 64;

#[derive(Debug)]
struct Retirement {
    submissions: Vec<Submission>,
}

impl Retirement {
    #[inline]
    fn is_complete(&self) -> bool {
        self.submissions.iter().all(Submission::is_complete)
    }

    fn wait(&self) {
        for submission in &self.submissions {
            let _ = submission.wait();
        }
    }

    fn wait_on(&mut self, stream: Option<StreamId>) -> Result<(), TensorError> {
        let mut failure = None;
        self.submissions.retain(|submission| {
            if !submission.is_complete() {
                return true;
            }
            if let Err(error) = submission.wait() {
                failure.get_or_insert(error);
            }
            false
        });

        if let Some(error) = failure {
            return Err(error);
        }

        if self
            .submissions
            .iter()
            .any(|submission| stream != Some(submission.event().stream()))
        {
            for submission in &self.submissions {
                submission.wait()?;
            }
            self.submissions.clear();
        } else if self.submissions.len() == MAX_RETIREMENTS {
            // Stream order permits overwriting the backing, but cannot discard
            // independently owned resources or an unobserved failure verdict.
            self.submissions.remove(0).wait()?;
        }

        Ok(())
    }
}

/// Persistent owned header: original allocation, capacity, alignment, domain, and return destination.
///
/// One `Box<Block>` moves through unique checkout, ready-cache publication, and escaping
/// `Arc` payload without reallocating the header on warm return.
///
/// Host origin is fixed at acquisition: absent `mapping` and `foreign` means the
/// global pointer and exact padded `alloc_layout`; `mapping` owns the original
/// OS base/extent independently of the aligned payload pointer. `charge` and
/// `Drop` consume those same facts. Neither origin depends on a live pool.
/// Scoped checkout borrows its issuing pool; promotion attaches that pool's
/// weak handle before escape. The final `Allocation`/`StorageLease` drop, on any
/// thread, returns this header to the live pool or destroys it directly after
/// the pool expires. Recorded last access is waited before physical release.
/// The first additional host origin must couple its plan, charge and destructor
/// as described in `memory::vm`, rather than adding an independent optional field.
pub struct Block {
    ptr: NonNull<u8>,
    alloc_layout: AllocLayout,
    capacity: usize,
    requested: usize,
    device: DeviceInstance,
    pool: Weak<Pool>,
    placement: AllocationPlacement,
    mapping: Option<Mapping>,
    foreign: Option<Box<ForeignBacking>>,
    retirement: Option<Box<Retirement>>,
}

impl Block {
    pub(crate) fn observe_device_release(
        &self,
    ) -> Option<crate::runtime::DeviceReleaseObservation> {
        self.foreign
            .as_ref()
            .map(|backing| backing.handle.observe_release())
    }

    /// Ordered reuse may precede completion; physical retirement may not.
    #[inline]
    pub(crate) fn ready_to_retire(&self) -> bool {
        self.retirement
            .as_ref()
            .is_none_or(|history| history.is_complete())
    }

    pub(crate) fn compatible_backend(&self, backend: &Arc<dyn Device>) -> bool {
        self.foreign
            .as_ref()
            .is_some_and(|backing| Arc::ptr_eq(&backing.backend, backend))
    }

    pub(crate) fn retire_after(&mut self, submission: Submission) {
        let history = self.retirement.get_or_insert_with(|| {
            Box::new(Retirement {
                submissions: Vec::new(),
            })
        });
        history.submissions.push(submission);
    }

    pub(crate) fn wait_on(&mut self, stream: Option<StreamId>) -> Result<(), TensorError> {
        if let Some(retirement) = &mut self.retirement {
            retirement.wait_on(stream)?;
        }
        Ok(())
    }

    pub(crate) fn from_device(handle: AllocationHandle, backend: Arc<dyn Device>) -> Box<Self> {
        let request = handle.request();
        #[cfg(test)]
        LIVE_HEADERS.with(|live| live.set(live.get() + 1));

        Box::new(Self {
            ptr: NonNull::new(handle.address()).expect("device allocation is nonnull"),
            alloc_layout: AllocLayout::from_size_align(request.bytes, request.alignment)
                .expect("checked device request"),
            capacity: request.bytes,
            requested: 0,
            device: request.device,
            pool: Weak::new(),
            placement: AllocationPlacement::default(),
            mapping: None,
            foreign: Some(Box::new(ForeignBacking { handle, backend })),
            retirement: None,
        })
    }

    #[inline]
    pub(crate) fn kind(&self) -> MemoryKind {
        self.foreign
            .as_ref()
            .map_or(MemoryKind::Host, |backing| backing.handle.kind())
    }

    /// Allocates `bytes` at `align`. `bytes == 0` is rejected; empty checkouts skip headers.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Allocation`](crate::error::ErrorKind::Allocation) if alignment is invalid, size overflows, or alloc fails.
    pub(crate) fn allocate_host(
        bytes: usize,
        align: usize,
        device: DeviceInstance,
    ) -> Result<Box<Self>, TensorError> {
        Self::allocate_backing((host_layout(bytes, align)?, None), bytes, device)
    }

    pub(crate) fn allocate_backing(
        (alloc_layout, mapping_bytes): (AllocLayout, Option<usize>),
        bytes: usize,
        device: DeviceInstance,
    ) -> Result<Box<Self>, TensorError> {
        debug_assert!(bytes != 0);

        let mapping = mapping_bytes.map(Mapping::allocate).transpose()?;
        let ptr = if let Some(mapping) = &mapping {
            mapping.aligned(alloc_layout.align())
        } else {
            // SAFETY: nonzero size layout as required by `alloc`.
            let raw = unsafe { alloc::alloc(alloc_layout) };
            if raw.is_null() {
                return Err(TensorError::allocation("host allocator returned null"));
            }
            // SAFETY: `raw` is non-null from a successful `alloc`.
            unsafe { NonNull::new_unchecked(raw) }
        };

        #[cfg(test)]
        LIVE_HEADERS.with(|live| live.set(live.get() + 1));
        Ok(Box::new(Self {
            ptr,
            alloc_layout,
            capacity: bytes,
            requested: 0,
            device,
            pool: Weak::new(),
            placement: AllocationPlacement::default(),
            mapping,
            foreign: None,
            retirement: None,
        }))
    }

    /// Allocation provenance survives every ready-cache return. A first-write
    /// preference does not establish observed page residency.
    #[inline]
    pub const fn placement(&self) -> AllocationPlacement {
        self.placement
    }

    #[inline]
    pub(crate) fn prefer_placement(&mut self, preferred: NumaLocation) {
        // Existing pages keep their original provenance; this records only the
        // initial write policy, never a relabeling of reused storage.
        if self.placement.preferred == NumaLocation::Unknown {
            self.placement.preferred = preferred;
        }
    }

    #[inline]
    pub(crate) fn attach_pool(&mut self, pool: Weak<Pool>) {
        self.pool = pool;
    }

    #[inline]
    pub(crate) fn note_requested(&mut self, bytes: usize) {
        self.requested = bytes;
    }

    #[inline]
    pub(crate) const fn requested(&self) -> usize {
        self.requested
    }

    #[inline]
    pub(crate) fn take_pool(&mut self) -> Weak<Pool> {
        mem::take(&mut self.pool)
    }

    #[inline]
    pub(crate) fn pool_strong(&self) -> Option<Arc<Pool>> {
        self.pool.upgrade()
    }

    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) const fn charge(&self) -> usize {
        if let Some(handle) = &self.foreign {
            return handle.handle.capacity();
        }
        match &self.mapping {
            Some(mapping) => mapping.bytes(),
            None => self.alloc_layout.size(),
        }
    }

    #[inline]
    pub(crate) const fn alignment(&self) -> usize {
        self.alloc_layout.align()
    }

    #[inline]
    pub(crate) const fn device(&self) -> DeviceInstance {
        self.device
    }

    #[inline]
    pub(crate) const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Some(retirement) = &self.retirement {
            retirement.wait();
        }

        #[cfg(test)]
        LIVE_HEADERS.with(|live| live.set(live.get() - 1));
        // SAFETY: global origin retains its exact allocation layout; mapping origin
        // drops its original OS extent after this body, never the interior pointer.
        unsafe {
            if self.mapping.is_none() && self.foreign.is_none() {
                alloc::dealloc(self.ptr.as_ptr(), self.alloc_layout);
            }
        }
        // Foreign backing drops after this body and after every recorded access.
        // Escaped handle clones keep its issuing owner alive beyond this header.
    }
}

// SAFETY: uniquely owned host/opaque device backing; original provider and
// last-access retirement are Send+Sync. The pool takes ownership before use,
// and device reuse checks the original backend, memory kind and stream order.
unsafe impl Send for Block {}

/// Headers still owned on this thread: allocated boxes minus destroyed boxes.
#[cfg(test)]
pub(crate) fn live_header_count() -> i64 {
    LIVE_HEADERS.with(Cell::get)
}

pub(crate) fn host_layout(size: usize, align: usize) -> Result<AllocLayout, TensorError> {
    if !align.is_power_of_two() {
        return Err(TensorError::allocation(
            "alignment must be a nonzero power of two",
        ));
    }

    let align_mask = align - 1;
    if size > isize::MAX as usize - align_mask {
        return Err(TensorError::allocation("allocation size overflowed"));
    }

    let layout = AllocLayout::from_size_align(size, align)
        .map_err(|_| TensorError::allocation("allocation size overflowed"))?;

    // Alignment slack is part of the layout we request. `capacity` stays the
    // caller's byte count; dealloc and the pool charge use this padded size.
    Ok(layout.pad_to_align())
}
