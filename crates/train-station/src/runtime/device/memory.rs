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
    /// Default allocation kind corresponding to the device's declared memory domain.
    pub const fn for_device(device: DeviceInstance) -> Self {
        match device.memory_domain() {
            MemoryDomain::Host => Self::Host,
            MemoryDomain::Device => Self::Device,
            MemoryDomain::Managed => Self::Managed,
        }
    }
}

/// Original backing ownership, independent of the registering runtime.
///
/// The last owner's destructor alone physically releases through its issuing context and original
/// metadata, possibly after runtime destruction or on another thread. Core drops handles directly
/// on validation failure and pool eviction without [`Device::deallocate`]. Clones postpone destruction
/// until every owner ends; asynchronous work retains ownership through last access.
///
/// # Native-object backends
///
/// In v0.4, CPU and CUDA backing is address-based; opaque device addresses prohibit host
/// dereferences and supply no native buffer-object binding. [`AllocationHandle::address`] exposes
/// only an address. [`crate::kernel::KernelCall`] carries addresses, layouts and capacities;
/// pooled storage cannot recover native resource objects. This ABI excludes address-free buffers.
///
/// The first backend needing native objects and suballocation offsets triggers a coordinated
/// provider/storage/kernel extension. The provider must carry a borrowed binding from original
/// backing through pooled storage into each invocation, identifying the issuing context owner,
/// resource, suballocation offset, available span and permitted access. Equal public context labels
/// do not prove owner identity. Host access, device addresses and map/unmap remain separate
/// capabilities; fabricated pointers cannot substitute for unavailable capabilities.
/// See [`crate::kernel::KernelCall`] for invocation and alias requirements.
///
/// Before enabling it, prove an address-free mock with a nonzero suballocation offset, delayed last
/// reader, wrong-context rejection and a read-only alias, alongside a direct-address control. Count
/// owning wrapper allocations for copy/scratch and measure tiny CPU dispatch before proposing a
/// public trait change.
///
/// # Address-based ownership example
///
/// This host-backed device owner retains its issuing context. A native `release` would enter
/// that context and free its original native allocation instead of dropping a box.
///
/// ```
/// use std::cell::UnsafeCell;
/// use std::sync::Arc;
///
/// use train_station::{AllocationHandle, AllocationRequest, DeviceMemory, MemoryKind};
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
/// The address is stable and covers the request's full capacity/alignment until this owner is
/// destroyed on any thread. Host/pinned/managed kinds are host accessible.
/// Drop releases through the original provider/context. For independently allocated
/// backing returned by [`Device::allocate`], `release_confirmation` returns `None`
/// only when physical release is infallible. A fallible owner returns one stable
/// confirmation and confirms it only after successful physical release in its
/// destructor. Unknown releases retain their original context without retry.
/// Lease adapters retain an already charged owner instead of acquiring another
/// charge; their destruction releases that ownership and can return `None`.
/// Device addresses are opaque and never host-dereferenced.
pub unsafe trait DeviceMemory: Any + Send + Sync {
    /// Stable base address of the original backing; device addresses remain host-opaque.
    fn address(&self) -> *mut u8;

    /// Shared confirmation, initially unconfirmed, set only after this owner's
    /// destructor successfully frees its physical backing. Return the same
    /// confirmation on every call. For backing returned by [`Device::allocate`],
    /// `None` promises infallible physical release. Uncharged lease adapters may
    /// return `None`; their destruction releases ownership of the existing backing.
    /// Fallible providers must retain uncertain backing and its issuing context,
    /// publish a bounded diagnostic, and never retry an ambiguous free.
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

    /// The issuing backing destructor calls this only after confirmed release.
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

/// Shared backing with no Tensor, execution or completion backlink. Dropping a handle releases one
/// reference; only the last owner destroys [`DeviceMemory`]. Consuming a handle does not prove last
/// access: submitted work retains ownership through every access. Core charges the independently
/// allocated handle returned by [`Device::allocate`]; derived lease bindings retain that charge.
/// Dropping a lease may return storage to the ready cache instead of physically releasing it.
#[derive(Clone)]
pub struct AllocationHandle {
    memory: Arc<dyn AllocationOwner>,
    request: AllocationRequest,
}

impl AllocationHandle {
    /// Records independently owned backing and its exact allocation contract.
    ///
    /// # Safety
    /// `memory` satisfies `request` in full, including kind, context, extent,
    /// alignment and independent deallocation. Logical initialization is tracked
    /// by the caller; sharing this handle never grants concurrent mutation.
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
    /// Original complete request satisfied by this backing.
    pub const fn request(&self) -> AllocationRequest {
        self.request
    }

    /// Allocation base address, without a provider-native resource object.
    /// Only host-accessible kinds admit host loads; tensor offsets live in layouts.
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
    /// Issuing device context retained by the allocation contract.
    pub const fn device(&self) -> DeviceInstance {
        self.request.device
    }

    #[inline]
    /// Host, pinned, device or managed memory kind of the original backing.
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

/// Open allocation/copy/completion backend. CPU operations remain synchronous.
///
/// # v0.4 allocation and charge contract
///
/// On a foreign-pool miss, core may round logical demand to a cache class, then
/// reserves that backing request's bytes before calling [`Device::allocate`].
/// The returned [`AllocationHandle::request`] must equal that complete request:
/// capacity and independently acquired backing charge both equal its byte count.
/// Alignment, device/context and [`MemoryKind`] cannot be renegotiated after
/// allocation. Unsupported requests must be refused without retaining new backing.
/// Empty pool checkouts and compatible ready hits do not call the allocator.
/// Direct calls to this trait do not themselves reserve a pool budget.
///
/// The shipping CUDA backend passes the byte count to its device, pinned-host or
/// managed allocation call and returns the same request. Ordinary CPU pool backing
/// uses the host allocator's separately computed layout/VM extent. Neither route
/// negotiates provider requirements. Driver/allocator-private overhead and physical
/// residency are outside this buffer charge; provider-acquired padding or a private
/// free cache must not be hidden there. Clones and submission leases retain the
/// original charge; they do not acquire another one. Confirmed physical release
/// retires it through the issuing owner, as described by [`DeviceMemory`].
///
/// A backend requiring explicit larger backing, memory-type selection or shared
/// slabs is outside this foreign-pool contract. Its first concrete consumer must
/// extend miss-path planning before registration: distinguish logical bytes,
/// usable capacity, charge, binding alignment, context and memory type, retaining
/// an exact-request default for existing providers. Reserve before allocation,
/// charge shared backing once through its last suballocation and pending reader,
/// and roll back failed acquisitions without releasing another live owner's
/// charge. Keep ready hits free of requirements queries. The 72-byte/4-KiB trace
/// and acceptance criteria are recorded at `memory/pool/device_pool.rs`, alongside
/// the existing allocator design's backing-budget contract (§7).
///
/// # Safety
/// Allocations honor their complete request, are disjoint from other live
/// allocations, and own original deallocation. Private retention must not escape
/// the pool backing charge; independent users retain core-provided leases.
/// Copies preserve initialized logical encodings and never access host-pageable
/// bytes asynchronously. Ready means complete; Submitted owns last-access
/// retirement, including partial failures. Returning Err or unwinding requires
/// all started accesses to have drained. Retained handles must not be mutated
/// through shared aliases. No implicit fallback to another device is permitted.
/// A backend that allocates pinned host staging must accept copies between its
/// own pinned and device allocations. Reject unsupported pinned requests in
/// `allocate`, before any copy can be submitted.
pub unsafe trait Device: Any + fmt::Debug + Send + Sync {
    /// Returns independent backing for exactly `request`, or refuses it without
    /// retaining new backing. Clean up partial acquisition before returning an
    /// error; a larger returned request cannot increase the prior reservation.
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError>;

    /// Consumes one handle, equivalent to dropping it by default.
    ///
    /// This convenience method is not a physical release callback. Clones,
    /// submissions or cached blocks can still own the backing, and core may
    /// drop those handles without invoking this method. Existing overrides
    /// remain callable; they must consume the handle without freeing its live
    /// address or assuming that the receiver issued it. Put required cleanup
    /// in the issuing [`DeviceMemory`] owner's destructor, which releases once
    /// after the final handle, independently of this receiver's lifetime.
    fn deallocate(&self, handle: AllocationHandle) {
        drop(handle);
    }

    /// Copies the prefix of two compatible allocations; four FFI-shaped arguments.
    ///
    /// # Safety
    /// Caller has exclusive destination access, initialized source bytes (or
    /// opaque padding never observed as values), and retains both until the
    /// returned completion establishes last access. Bounds/context are checked
    /// by the backend. This is an unsafe extension primitive, not Tensor copy.
    #[allow(clippy::too_many_arguments)] // Required receiver/destination/source/extent FFI boundary.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError>;
    /// Whether `copy` can read this exact peer allocation directly. This query
    /// inspects eligibility without reading contents or enqueuing work. False
    /// selects pool-accounted pinned staging; errors refuse the route before
    /// any copy. Direct access requires opt-in.
    fn supports_peer_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Whether an upload can read this exact foreign pinned allocation.
    /// This query inspects eligibility without reading contents or enqueuing work.
    /// Host accessibility alone does not establish DMA compatibility; only
    /// return true when `copy` accepts it.
    ///
    /// In v0.4 a declined direct peer route uses one source-owned pinned buffer
    /// when this returns true. Otherwise core reserves a second, destination-owned
    /// pinned buffer before downloading, waits for the download, and copies the
    /// bytes on the CPU. Source staging retires after that CPU read; destination
    /// staging survives the upload's last access. Both allocations share the pool
    /// budget. A staging allocation refusal or query error precedes download,
    /// and an error after submission never causes a route retry.
    ///
    /// Backends sharing this same registered owner already accept their own
    /// staging. Foreign registrations/handles require this explicit opt-in.
    fn supports_staging_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Whether this backend can fill dense elements of this exact dtype.
    /// Value and empty constructors on non-CPU devices return `ErrorKind::Device`
    /// when this capability is absent. Data-carrying constructors upload supplied values.
    fn supports_fill(&self, _dtype: &Dtype) -> bool {
        false
    }

    /// Repeats an element encoding over exactly `bytes` of the destination prefix.
    /// Spare capacity after that logical extent is untouched, even when it is
    /// not divisible by the encoding width. Zero bytes is a no-op.
    ///
    /// # Safety
    /// The caller has exclusive destination access and retains it through last
    /// access. The encoding has the width and representation of a dense dtype
    /// accepted by `supports_fill`. The backend checks context, nonempty encoding,
    /// `bytes <= destination.capacity()` and divisibility of `bytes` by the
    /// encoding width before any access. Submitted work owns its encoding, code
    /// and context; no borrowed encoding escapes.
    /// Returning Err or unwinding drains every started access, as with `copy`.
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

    /// Opts into predecessor-aware copy submission in this context.
    /// Catalog construction freezes this declaration. Kernels opt in separately
    /// through `Kernel::ACCEPTS_DEPENDENCIES`.
    fn supports_dependencies(&self) -> bool {
        false
    }

    /// Copies after every predecessor succeeds; absence uses the synchronous path.
    ///
    /// # Safety
    /// The `copy` contract applies, except source initialization follows the
    /// dependencies. An override accepts all dependencies before any access,
    /// propagates predecessor failure without reading invalid data, and retains
    /// dependencies through last access. Different streams are never implicitly ordered.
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

    /// Waits for this backend's submitted work, reporting any completion failure.
    fn synchronize(&self) -> Result<(), TensorError>;
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<AllocationHandle>();
const _: () = assert_send_sync::<MemoryKind>();
