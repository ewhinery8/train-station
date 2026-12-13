//! Address-based host/device ownership: exclusive allocations and shared leases.
//!
//! A pooled foreign block retains its original allocation handle and backend.
//! `StorageLease::device_handle` adapts this storage to the current address ABI;
//! it does not expose the original provider-native object. The native-object
//! extension described by [`DeviceMemory`] must preserve that object and its
//! suballocation offset through the pool, then borrow them for invocation.
//! Synchronous bindings should borrow the existing owner without an additional
//! owning wrapper, while preserving direct CPU pointer access.
//!
//! An asynchronous binding must retain the original lease, resource and issuing
//! context until every reader and writer retires, including failed work. A raw
//! object identifier or a borrowed mapping guard alone cannot keep backing live.
//! Reuse and physical release follow last access, including aliases and saved
//! readers, independently of output readiness or the registering runtime's life.

use std::alloc::Layout as AllocLayout;
use std::mem;
use std::sync::Arc;

use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::memory::NumaLocation;
use crate::memory::headers::{Block, host_layout};
use crate::memory::pool::AllocationRequest;
use crate::runtime::{AllocationHandle, DeviceInstance, DeviceMemory, MemoryKind, Submission};

/// Exclusive host buffer. Bytes stay uninitialized until published as a lease.
///
/// Nonempty payloads hold one persistent [`Block`] header. Empty allocations carry
/// no header. Escaping publication wraps this type in `Arc` without reallocating
/// the header. Owned pool checkouts retain their issuing pool's weak handle;
/// borrowed scratch returns through [`ScopedAllocation`](crate::memory::pool::ScopedAllocation)
/// before its pool expires.
pub(crate) struct Allocation {
    /// Persistent header when nonempty. `None` is empty (no provider bytes).
    pub(in crate::memory) block: Option<Box<Block>>,
    /// Empty dangling layout; unused when `block` is `Some`.
    empty_layout: AllocLayout,
    /// Device for empty allocations; nonempty reads [`Block::device`].
    empty_device: DeviceInstance,
    empty_kind: MemoryKind,
}

/// Shared immutable ownership of a completed allocation.
pub(crate) struct StorageLease {
    inner: Arc<Allocation>,
}

impl Allocation {
    pub(crate) fn empty_request(request: &AllocationRequest) -> Result<Self, TensorError> {
        let mut allocation = Self::allocate_host(0, request.alignment, request.device)?;
        allocation.empty_kind = request.kind;
        Ok(allocation)
    }

    pub(crate) fn retire_after(&mut self, submission: Submission) {
        if let Some(block) = &mut self.block {
            block.retire_after(submission);
        }
    }

    /// Allocate `bytes` at `align`. `bytes == 0` is empty and does not call the allocator.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Allocation`] if alignment is invalid, the size overflows
    /// layout limits, or the allocator returns null.
    pub(crate) fn allocate_host(
        bytes: usize,
        align: usize,
        device: DeviceInstance,
    ) -> Result<Self, TensorError> {
        let empty_layout = host_layout(0, align)?;
        if bytes == 0 {
            return Ok(Self {
                block: None,
                empty_layout,
                empty_device: device,
                empty_kind: MemoryKind::Host,
            });
        }

        Ok(Self {
            block: Some(Block::allocate_host(bytes, align, device)?),
            empty_layout,
            empty_device: device,
            empty_kind: MemoryKind::Host,
        })
    }

    pub(crate) fn from_block(block: Box<Block>) -> Self {
        let empty_layout =
            AllocLayout::from_size_align(0, block.alignment()).expect("power-of-two align");
        let empty_device = block.device();

        Self {
            block: Some(block),
            empty_layout,
            empty_device,
            empty_kind: MemoryKind::Host,
        }
    }

    /// Empty allocation. No header and no pool handle.
    #[inline]
    pub(crate) fn empty(device: DeviceInstance) -> Self {
        Self {
            block: None,
            empty_layout: EMPTY_LAYOUT,
            empty_device: device,
            empty_kind: MemoryKind::Host,
        }
    }

    /// Consumes exclusive storage after initialization is proven.
    pub(crate) fn into_lease(self) -> StorageLease {
        if let Some(block) = self.block.as_ref()
            && let Some(pool) = block.pool_strong()
        {
            pool.note_escaping_arc();
        }

        StorageLease {
            inner: Arc::new(self),
        }
    }

    /// Checks that `layout` fits this allocation, using encoded width separately
    /// from the packed element-stride span already stored on `layout`.
    pub(crate) fn bind_layout(
        &self,
        layout: &Layout,
        encoded_width: usize,
    ) -> Result<(), TensorError> {
        match storage_span(layout, encoded_width)? {
            None => Ok(()),
            Some((_, end)) => {
                if end > self.capacity() {
                    Err(TensorError::new(
                        ErrorKind::Layout,
                        "layout address span exceeds allocation capacity",
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn placement(&self) -> super::AllocationPlacement {
        self.block
            .as_ref()
            .map_or_else(super::AllocationPlacement::default, |block| {
                block.placement()
            })
    }

    #[inline]
    pub(crate) fn prefer_placement(&mut self, preferred: NumaLocation) {
        if let Some(block) = self.block.as_mut() {
            block.prefer_placement(preferred);
        }
    }

    #[inline]
    pub(crate) fn charge(&self) -> usize {
        match self.block.as_ref() {
            Some(block) => block.charge(),
            None => 0,
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        match self.block.as_ref() {
            Some(block) => block.capacity(),
            None => 0,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.block.is_none()
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        match self.block.as_ref() {
            Some(block) => block.as_ptr(),
            None => self.empty_layout.dangling_ptr().as_ptr(),
        }
    }

    #[inline]
    pub(crate) fn device(&self) -> DeviceInstance {
        match self.block.as_ref() {
            Some(block) => block.device(),
            None => self.empty_device,
        }
    }

    /// Base pointer for raw uninitialized writes. Empty allocations must not be written.
    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        match self.block.as_mut() {
            Some(block) => block.as_mut_ptr(),
            None => self.empty_layout.dangling_ptr().as_ptr(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn header_identity(&self) -> Option<*const Block> {
        self.block
            .as_ref()
            .map(|block| std::ptr::from_ref(&**block))
    }
}

/// Unique output body, or a shared lease once an observer needs an `Arc`.
pub(crate) enum StorageBody {
    /// One owner. Drop returns the block through the runtime pool.
    Unique(Allocation),
    /// Shared immutable bytes.
    Shared(StorageLease),
}

impl StorageBody {
    #[inline]
    pub(crate) fn bytes(&self) -> (*const u8, usize) {
        match self {
            Self::Unique(allocation) => (allocation.as_ptr(), allocation.capacity()),
            Self::Shared(lease) => (lease.as_ptr(), lease.capacity()),
        }
    }

    #[inline]
    pub(crate) fn allocation_mut(&mut self) -> Option<&mut Allocation> {
        match self {
            Self::Unique(allocation) => Some(allocation),
            Self::Shared(lease) => lease.get_mut(),
        }
    }

    /// Promotes a unique body to a shared lease and returns a clone.
    ///
    /// Already-shared bodies clone the existing `Arc`.
    pub(crate) fn share(&mut self) -> StorageLease {
        let device = match self {
            Self::Shared(lease) => return StorageLease::clone(lease),
            Self::Unique(allocation) => allocation.device(),
        };

        let replaced = mem::replace(self, Self::Unique(Allocation::empty(device)));
        match replaced {
            Self::Unique(allocation) => {
                let lease = allocation.into_lease();
                let shared = StorageLease::clone(&lease);
                *self = Self::Shared(lease);
                shared
            }
            Self::Shared(lease) => {
                let shared = StorageLease::clone(&lease);
                *self = Self::Shared(lease);
                shared
            }
        }
    }
}

impl StorageLease {
    /// Owns an address-based adapter; each call constructs a new `Arc` wrapper
    /// around a cloned lease through [`AllocationHandle::new`]. Cloning the lease
    /// shares its allocation; it does not copy payload bytes or acquire backing.
    /// The adapter preserves the original context and pool return path, but cannot
    /// retrieve a native resource object. An asynchronous consumer retains it or
    /// the original lease through last access; its address alone owns nothing.
    pub(crate) fn device_handle(&self) -> AllocationHandle {
        let request = AllocationRequest {
            bytes: self.capacity(),
            alignment: self
                .inner
                .block
                .as_ref()
                .map_or(self.inner.empty_layout.align(), |block| block.alignment()),
            device: self.device(),
            kind: self
                .inner
                .block
                .as_ref()
                .map_or(self.inner.empty_kind, |block| block.kind()),
        };

        // SAFETY: the lease retains the full address-based backing and original owner.
        unsafe { AllocationHandle::new(request, self.clone()) }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.inner.as_ptr()
    }

    #[inline]
    pub(crate) fn device(&self) -> DeviceInstance {
        self.inner.device()
    }

    #[inline]
    pub(crate) fn allocation(&self) -> &Allocation {
        &self.inner
    }

    /// Ownership-consuming uniqueness proof. Observation of `strong_count` is not a proof.
    pub(crate) fn try_unwrap(self) -> Result<Allocation, Self> {
        match Arc::try_unwrap(self.inner) {
            Ok(allocation) => Ok(allocation),
            Err(inner) => Err(Self { inner }),
        }
    }

    /// Mutable uniqueness proof for a published lease.
    pub(crate) fn get_mut(&mut self) -> Option<&mut Allocation> {
        Arc::get_mut(&mut self.inner)
    }
}

// SAFETY: the immutable host/device lease retains the original backing owner.
unsafe impl DeviceMemory for StorageLease {
    fn address(&self) -> *mut u8 {
        self.as_ptr().cast_mut()
    }
}

impl Clone for StorageLease {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let Some(mut block) = self.block.take() else {
            return;
        };
        let requested = block.requested();
        let pool = block.take_pool();

        if let Some(pool) = pool.upgrade() {
            pool.release_requested(requested);
            pool.try_return(block);
            return;
        }

        // The persistent header owns the original provider even after its pool dies.
        drop(block);
    }
}

// SAFETY: unique host/opaque device backing or empty dangling pointer; no `Rc`, `RefCell`, or
// owner-thread cells. `Weak<Pool>` is `Send + Sync`. Exclusive writes use
// `&mut Allocation` until `into_lease` freezes the bytes. Drop uses the
// original provider on any thread, or transfers a `Block` once.
unsafe impl Send for Allocation {}
// SAFETY: shared `&Allocation` cannot write the buffer; mutation needs `&mut`.
// Host observation follows completion; device writes require unpublished exclusive
// bindings or the declared stream order. Original backend destruction is thread-safe.
unsafe impl Sync for Allocation {}

const EMPTY_LAYOUT: AllocLayout = match AllocLayout::from_size_align(0, 1) {
    Ok(layout) => layout,
    Err(_) => panic!("alignment 1 is valid"),
};

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Allocation>();
const _: () = assert_send_sync::<StorageLease>();

/// Packed-stride address span, with encoded width checked separately.
///
/// Empty layouts return `None` and do not compute element addresses. Nonempty
/// layouts replace the conservative final packed stride with encoded width.
fn storage_span(
    layout: &Layout,
    encoded_width: usize,
) -> Result<Option<(usize, usize)>, TensorError> {
    if encoded_width == 0 {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "encoded width must be nonzero",
        ));
    }

    if encoded_width > layout.element_stride() {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "encoded width exceeds packed element stride",
        ));
    }

    Ok(layout
        .address_span()
        .map(|(start, end)| (start, end - layout.element_stride() + encoded_width)))
}

#[cfg(test)]
mod tests;
