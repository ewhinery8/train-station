//! Address-based device backing and the open provider boundary.

use std::any::Any;
use std::fmt;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crate::TensorError;
use crate::dtype::Dtype;
use crate::kernel::KernelOutcome;
use crate::memory::{AllocationRequest, Pool};
use crate::runtime::{DeviceInstance, MemoryDomain, Submission};

/// Allocation space; pinned and managed allocations never alias ordinary host blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum MemoryKind {
    /// Ordinary host-accessible allocation.
    Host,
    /// Device allocation whose address is opaque to host code.
    Device,
    /// Host-accessible memory pinned for device transfers.
    PinnedHost,
    /// Allocation addressable by both host and device.
    Managed,
}

impl MemoryKind {
    #[inline]
    /// The default allocation kind for the device's memory domain.
    pub const fn for_device(device: DeviceInstance) -> Self {
        match device.memory_domain() {
            MemoryDomain::Host => Self::Host,
            MemoryDomain::Device => Self::Device,
            MemoryDomain::Managed => Self::Managed,
        }
    }
}

/// Owner of the backing memory behind an [`AllocationHandle`], independent of the runtime
/// that registered it.
///
/// The last owner's destructor alone physically releases the backing through its issuing
/// context, possibly after the runtime is gone or on another thread. Clones of a handle
/// postpone destruction until every owner ends, and asynchronous work keeps ownership
/// through its last access. The core may drop handles directly, on validation failure or
/// pool eviction, without calling [`Device::deallocate`].
///
/// Backing is address-based. [`AllocationHandle::address`] exposes only an address, and
/// [`KernelCall`](crate::kernel::KernelCall) carries addresses, layouts and capacities; native
/// buffer objects, suballocation offsets and address-free buffers are not supported. Device
/// addresses are opaque and are never dereferenced on the host. See
/// [`KernelCall`](crate::kernel::KernelCall) for invocation and alias requirements.
///
/// # Examples
///
/// A host-backed owner that retains its issuing context. A native `release` would enter that
/// context and free its original allocation instead of dropping a box.
///
/// ```
/// use std::cell::UnsafeCell;
/// use std::sync::Arc;
///
/// use train_station::memory::AllocationRequest;
/// use train_station::runtime::{AllocationHandle, DeviceMemory, MemoryKind};
///
/// #[repr(C, align(64))]
/// struct Bytes([u8; 64]);
///
/// struct Context;
/// impl Context {
///     fn release(&self, bytes: Box<UnsafeCell<Bytes>>) {
///         drop(bytes);
///     }
/// }
///
/// struct Backing {
///     bytes: Option<Box<UnsafeCell<Bytes>>>,
///     context: Arc<Context>,
/// }
///
/// // SAFETY: the box supplies stable, disjoint storage; only exclusive device
/// // access may write it. Drop retains the original context on any thread.
/// unsafe impl Sync for Backing {}
/// // SAFETY: the allocation remains stable until the last owner drops it.
/// unsafe impl DeviceMemory for Backing {
///     fn address(&self) -> *mut u8 {
///         self.bytes.as_ref().unwrap().get().cast()
///     }
/// }
///
/// impl Drop for Backing {
///     fn drop(&mut self) {
///         self.context.release(self.bytes.take().unwrap());
///     }
/// }
///
/// // The allocation portion of Device::allocate for this fixed-size example.
/// fn allocate(context: Arc<Context>, request: AllocationRequest) -> AllocationHandle {
///     assert_eq!(
///         (request.bytes(), request.alignment(), request.kind()),
///         (64, 64, MemoryKind::Device),
///     );
///     let memory = Backing {
///         bytes: Some(Box::new(UnsafeCell::new(Bytes([0; 64])))),
///         context,
///     };
///     // SAFETY: stable 64-byte backing with exact alignment and original owner.
///     unsafe { AllocationHandle::new(request, memory) }
/// }
/// ```
///
/// # Safety
///
/// - The address is stable and covers the request's full capacity and alignment until this
///   owner is destroyed, on any thread. Host, pinned and managed kinds are host accessible.
/// - Dropping the owner releases the backing through its original provider and context.
/// - For backing returned by [`Device::allocate`], `release_confirmation` returns `None`
///   only when physical release is infallible. A fallible owner returns one stable
///   confirmation and confirms it only after its destructor has freed the backing. A
///   release of unknown outcome keeps its original context and is never retried.
/// - Adapters over an already charged owner may return `None`; they do not acquire another
///   charge.
pub unsafe trait DeviceMemory: Any + Send + Sync {
    /// Stable base address of the original backing; device addresses remain host-opaque.
    fn address(&self) -> *mut u8;

    /// Confirmation that this owner's destructor freed its physical backing, or `None`.
    ///
    /// Return the same confirmation on every call. It starts unconfirmed and is set only
    /// after the destructor frees the backing successfully. `None` promises that physical
    /// release is infallible. A fallible provider must retain backing whose release is
    /// uncertain together with its issuing context, publish a bounded diagnostic, and never
    /// retry an ambiguous free.
    #[inline]
    fn release_confirmation(&self) -> Option<ReleaseConfirmation> {
        None
    }
}

/// Shared evidence that a fallible backing destructor completed its physical free.
#[derive(Clone, Debug, Default)]
pub struct ReleaseConfirmation(Arc<AtomicBool>);

impl ReleaseConfirmation {
    #[inline]
    /// Creates an initially unconfirmed physical release observation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the release as complete; call it from the backing destructor only after the free
    /// succeeded.
    #[inline]
    pub fn confirm(&self) {
        self.0.store(true, Ordering::Release);
    }

    #[inline]
    /// Whether the issuing destructor has confirmed successful physical release.
    pub fn is_confirmed(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

struct BackingCharge {
    pool: Weak<Pool>,
    bytes: usize,
}

trait AllocationOwner: Send + Sync {
    fn address(&self) -> *mut u8;
    fn confirmation(&self) -> Option<ReleaseConfirmation>;
    fn charge(&self) -> &OnceLock<BackingCharge>;
}

// One allocation, as before: the generic backing and its charge share the Arc.
struct OwnedMemory<M: DeviceMemory> {
    memory: ManuallyDrop<M>,
    charge: OnceLock<BackingCharge>,
}

impl<M: DeviceMemory> AllocationOwner for OwnedMemory<M> {
    #[inline]
    fn address(&self) -> *mut u8 {
        self.memory.address()
    }

    #[inline]
    fn confirmation(&self) -> Option<ReleaseConfirmation> {
        self.memory.release_confirmation()
    }

    #[inline]
    fn charge(&self) -> &OnceLock<BackingCharge> {
        &self.charge
    }
}

impl<M: DeviceMemory> Drop for OwnedMemory<M> {
    fn drop(&mut self) {
        let confirmation = self.memory.release_confirmation();

        // SAFETY: the last Arc uniquely owns M; this is its sole destruction.
        // Its destructor is the physical release hook, before charge retirement.
        unsafe { ManuallyDrop::drop(&mut self.memory) };

        if confirmation
            .as_ref()
            .is_none_or(ReleaseConfirmation::is_confirmed)
            && let Some(charge) = self.charge.get()
            && let Some(pool) = charge.pool.upgrade()
        {
            pool.release_device_charge(charge.bytes);
        }
    }
}

pub(crate) struct DeviceReleaseObservation {
    unique: bool,
    confirmation: Option<ReleaseConfirmation>,
}

impl DeviceReleaseObservation {
    #[inline]
    pub(crate) fn is_confirmed(&self) -> bool {
        self.unique
            && self
                .confirmation
                .as_ref()
                .is_none_or(ReleaseConfirmation::is_confirmed)
    }
}

/// Shared, reference-counted backing memory with no link to a tensor, execution or completion.
///
/// Dropping a handle releases one reference; only the last owner destroys the
/// [`DeviceMemory`]. Consuming a handle does not prove the last access: submitted work keeps
/// ownership through every access. The core charges the independently allocated handle
/// returned by [`Device::allocate`]; handles derived from it share that charge, and dropping
/// one may return storage to the ready cache instead of freeing it.
#[derive(Clone)]
pub struct AllocationHandle {
    memory: Arc<dyn AllocationOwner>,
    request: AllocationRequest,
}

impl AllocationHandle {
    /// Wraps independently owned backing together with the request it satisfies.
    ///
    /// # Safety
    ///
    /// `memory` must satisfy `request` in full: kind, context, extent, alignment and
    /// independent deallocation. The caller tracks logical initialization, and sharing the
    /// handle never grants concurrent mutation.
    pub unsafe fn new(request: AllocationRequest, memory: impl DeviceMemory) -> Self {
        Self {
            memory: Arc::new(OwnedMemory {
                memory: ManuallyDrop::new(memory),
                charge: OnceLock::new(),
            }),
            request,
        }
    }

    pub(crate) fn attach_charge(&self, pool: &Arc<Pool>, bytes: usize) {
        let charge = BackingCharge {
            pool: Arc::downgrade(pool),
            bytes,
        };
        assert!(
            self.memory.charge().set(charge).is_ok(),
            "backing charged once"
        );
    }

    pub(crate) fn observe_release(&self) -> DeviceReleaseObservation {
        DeviceReleaseObservation {
            unique: Arc::strong_count(&self.memory) == 1,
            confirmation: self.memory.confirmation(),
        }
    }

    #[inline]
    /// The complete allocation request this backing satisfies.
    pub const fn request(&self) -> AllocationRequest {
        self.request
    }

    /// Base address of the allocation.
    ///
    /// Only host-accessible kinds may be read on the host. Tensor offsets live in layouts,
    /// not in this address.
    #[inline]
    pub fn address(&self) -> *mut u8 {
        self.memory.address()
    }

    #[inline]
    /// Backing capacity in bytes, independent of a tensor's logical extent.
    pub const fn capacity(&self) -> usize {
        self.request.bytes
    }

    #[inline]
    /// The device that issued this backing.
    pub const fn device(&self) -> DeviceInstance {
        self.request.device
    }

    #[inline]
    /// Memory kind of the backing: host, pinned host, device or managed.
    pub const fn kind(&self) -> MemoryKind {
        self.request.kind
    }
}

impl fmt::Debug for AllocationHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AllocationHandle")
            .field("request", &self.request)
            .finish_non_exhaustive()
    }
}

/// Backend that allocates, copies and synchronizes memory for one device context.
///
/// CPU operations are synchronous.
///
/// # Allocation and charge contract
///
/// On a miss in a pool that does not own the device, the core may round the logical demand
/// up to a cache class and reserves that many bytes before calling [`Device::allocate`].
/// The returned [`AllocationHandle::request`] must equal that complete request: its capacity
/// and its independently acquired backing charge both equal the requested byte count.
/// Alignment, device context and [`MemoryKind`] cannot be renegotiated after allocation, and
/// an unsupported request must be refused without retaining new backing. Empty pool
/// checkouts and compatible ready hits do not call the allocator, and calling this trait
/// directly does not reserve pool budget.
///
/// Driver or allocator-private overhead and physical residency are outside the buffer
/// charge; padding acquired by the provider or a private free cache must not be hidden
/// there. Clones and submission leases keep the original charge rather than acquiring
/// another, and a confirmed physical release retires it as described on [`DeviceMemory`].
///
/// # Safety
///
/// - Allocations honor their complete request, are disjoint from other live allocations and
///   own their deallocation. Private retention must not escape the pool backing charge.
/// - Copies preserve initialized logical encodings and never access host-pageable bytes
///   asynchronously.
/// - A [`KernelOutcome::Ready`] result means the work is complete; a submitted result owns
///   retirement after the last access, including after partial failure. Returning an error
///   or unwinding requires every started access to have drained.
/// - Retained handles must not be mutated through shared aliases, and there is no implicit
///   fallback to another device.
/// - A backend that allocates pinned host staging must accept copies between its own pinned
///   and device allocations, and must reject unsupported pinned requests in `allocate`,
///   before any copy can be submitted.
pub unsafe trait Device: Any + fmt::Debug + Send + Sync {
    /// Returns independent backing for exactly `request`, or refuses it without retaining
    /// new backing.
    ///
    /// Clean up any partial acquisition before returning an error. A larger returned request
    /// does not increase the reservation already made.
    ///
    /// # Errors
    ///
    /// An error, typically [`ErrorKind::Device`](crate::ErrorKind::Device) or
    /// [`ErrorKind::Allocation`](crate::ErrorKind::Allocation), when the request is
    /// unsupported or the backing cannot be acquired.
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError>;

    /// Consumes one handle; by default this is the same as dropping it.
    ///
    /// This is not a physical release callback. Clones, submissions or cached blocks can still
    /// own the backing, and the core may drop handles without calling this method. An override
    /// must consume the handle without freeing its live address and without assuming that this
    /// receiver issued it. Put required cleanup in the issuing [`DeviceMemory`] owner's
    /// destructor, which runs once after the final handle regardless of this receiver's
    /// lifetime.
    fn deallocate(&self, handle: AllocationHandle) {
        drop(handle);
    }

    /// Copies the first `bytes` bytes of `source` into `destination`.
    ///
    /// The backend checks bounds and context. This is a low-level extension primitive, not
    /// the tensor copy operation.
    ///
    /// # Errors
    ///
    /// An error, typically [`ErrorKind::Device`](crate::ErrorKind::Device), when the
    /// allocations are incompatible or `bytes` exceeds either capacity.
    ///
    /// # Safety
    ///
    /// The caller has exclusive access to `destination`, `source` holds initialized bytes (or
    /// opaque padding never observed as values), and the caller keeps both allocations alive
    /// until the returned outcome establishes the last access.
    #[allow(clippy::too_many_arguments)] // Required receiver/destination/source/extent FFI boundary.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError>;
    /// Whether `copy` can read this peer allocation directly.
    ///
    /// The query inspects eligibility without reading contents or enqueuing work. `false`
    /// (the default) selects pool-accounted pinned staging; an error refuses the route before
    /// any copy. Direct access requires opting in by returning `true`.
    fn supports_peer_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Whether an upload can read this pinned allocation owned by another registration.
    ///
    /// The query inspects eligibility without reading contents or enqueuing work. Host
    /// accessibility alone does not establish DMA compatibility; return `true` only when
    /// `copy` accepts the allocation.
    ///
    /// When a direct peer route is declined, `true` lets the transfer stage through one
    /// source-owned pinned buffer. Otherwise the core reserves a second, destination-owned
    /// pinned buffer, waits for the download and copies the bytes on the CPU. Both buffers
    /// share the pool budget. A staging refusal or a query error happens before the download,
    /// and an error after submission never retries another route.
    ///
    /// Allocations from this same registered backend are always accepted; allocations from
    /// other registrations require this opt-in.
    fn supports_staging_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Whether this backend can fill dense elements of `dtype`.
    ///
    /// Without this capability, value and empty constructors on a non-CPU device fail with
    /// [`ErrorKind::Device`](crate::ErrorKind::Device); constructors that carry data upload
    /// their values instead.
    fn supports_fill(&self, _dtype: &Dtype) -> bool {
        false
    }

    /// Repeats `encoding` over exactly the first `bytes` bytes of `destination`.
    ///
    /// Spare capacity after that extent is untouched, and zero bytes is a no-op. The backend
    /// checks the context, that `encoding` is nonempty, that `bytes <= destination.capacity()`
    /// and that `bytes` is a multiple of the encoding width, all before any access. Submitted
    /// work owns its encoding; no borrowed encoding escapes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) by default, because the default
    /// implementation does not support native fill; overrides report failed checks or
    /// submissions.
    ///
    /// # Safety
    ///
    /// The caller has exclusive access to `destination` and keeps it alive through the last
    /// access. `encoding` has the width and representation of a dense dtype accepted by
    /// [`supports_fill`](Self::supports_fill). Returning an error or unwinding drains every
    /// started access, as with `copy`.
    #[allow(clippy::too_many_arguments)] // Receiver/destination/encoding/extent FFI boundary.
    unsafe fn fill(
        &self,
        _destination: &mut AllocationHandle,
        _encoding: &[u8],
        _bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        Err(TensorError::device(
            "device does not support native constant fill",
        ))
    }

    /// Whether this backend accepts predecessor dependencies on copy submission.
    ///
    /// Catalog construction freezes this declaration. Kernels opt in separately through
    /// `Kernel::ACCEPTS_DEPENDENCIES`.
    fn supports_dependencies(&self) -> bool {
        false
    }

    /// Copies after every predecessor in `dependencies` succeeds.
    ///
    /// The default implementation waits for each dependency and then calls
    /// [`copy`](Self::copy).
    ///
    /// # Errors
    ///
    /// The failure of any dependency, or any error `copy` can return.
    ///
    /// # Safety
    ///
    /// The contract of [`copy`](Self::copy) applies, except that the source is initialized
    /// once the dependencies complete. An override accepts all dependencies before any access,
    /// propagates a predecessor's failure without reading invalid data, and keeps the
    /// dependencies alive through the last access. Different streams are never implicitly
    /// ordered.
    unsafe fn copy_after(
        &self,
        (destination, source): (&mut AllocationHandle, &AllocationHandle),
        (bytes, dependencies): (usize, &[Submission]),
    ) -> Result<KernelOutcome, TensorError> {
        for dependency in dependencies {
            dependency.wait()?;
        }
        // SAFETY: predecessor success establishes source initialization; caller
        // retains both complete allocation owners with exclusive destination.
        unsafe { self.copy(destination, source, bytes) }
    }

    /// Waits for this backend's submitted work to finish.
    ///
    /// # Errors
    ///
    /// The failure of any submitted work.
    fn synchronize(&self) -> Result<(), TensorError>;
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<AllocationHandle>();
const _: () = assert_send_sync::<MemoryKind>();
