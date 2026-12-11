//! Frozen dtype and device tables assembled at runtime build.

use std::any::TypeId;
use std::cell::{Cell, Ref, RefCell};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ptr;
use std::sync::Arc;

use crate::dtype::{CatalogDtypeId, CatalogToken, Dtype, DtypeIdentity, F32_DTYPE, F64_DTYPE};
use crate::kernel::{DispatchMode, KernelDescriptor, KernelFeature};
use crate::operation::{CastTable, Numerics, OperationDescriptor};
use crate::ops::shared::simd::CpuFeatures;
use crate::plan::{GeneratorDescriptor, GradientSupport, LoweringDescriptor};

use crate::runtime::device::{DeviceIdentity, DeviceInstance};
use crate::runtime::{
    CatalogDeviceId, CatalogRevision, ClientId, CpuExecutor, Device, HardwareSnapshot,
};

/// One registration owner shared by runtime forks; invocation leases remain
/// separate. The last fork releases registration without retaining a parent graph.
pub(super) struct ClientRegistration {
    pub(super) executor: Arc<CpuExecutor>,
    pub(super) client: ClientId,
    pub(super) hardware: RefCell<HardwareSnapshot>,
    pub(super) preferred_numa: Cell<Option<u32>>,
}

impl ClientRegistration {
    /// Cached executor snapshot, reloaded when the executor's topology epoch
    /// passes the cached profile's. Steady state is one epoch load: no reader
    /// count or `Arc` RMW. `refresh_body` bumps the epoch before installing the
    /// profile stamped with it, so a reload during that gap sees the old epoch
    /// and retries on the next call. A reentrant caller that still holds a
    /// borrow keeps the previous snapshot, as a racing `refresh_topology` would.
    pub(super) fn hardware(&self) -> Ref<'_, HardwareSnapshot> {
        let epoch = self.executor.topology_epoch();

        if self.hardware.borrow().epoch() != epoch
            && let Ok(mut cached) = self.hardware.try_borrow_mut()
        {
            *cached = self.executor.hardware();
            self.preferred_numa
                .set(self.executor.preferred_numa(self.client, &cached));
        }

        self.hardware.borrow()
    }
}

impl Drop for ClientRegistration {
    fn drop(&mut self) {
        self.executor.release_client(self.client);
    }
}

/// Hasher of the operation-type table. A `TypeId` is already a well-mixed hash and
/// feeds it as one word, so every apply looks its operation up without rehashing.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TypeIdHasher(u64);

impl Hasher for TypeIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(byte);
        }
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        self.0 = word;
    }
}

/// Frozen dtype, device, operation and kernel tables built by
/// [`RuntimeBuilder::build`](crate::RuntimeBuilder::build).
///
/// A catalog is immutable and `Send + Sync`, so runtimes on several threads can share it
/// through [`Runtime::from_shared`](crate::Runtime::from_shared).
pub struct Catalog {
    pub(super) requires_library_helpers: bool,
    pub(super) token: CatalogToken,
    pub(super) dtypes: Box<[Dtype]>,
    pub(super) devices: Box<[DeviceInstance]>,
    pub(super) default_device: Option<DeviceInstance>,
    pub(super) device_backends: Box<[Option<Arc<dyn Device>>]>,
    pub(super) device_dependencies: Box<[bool]>,
    pub(crate) operation_types: HashMap<TypeId, u32, BuildHasherDefault<TypeIdHasher>>,
    pub(crate) operations: Box<[OperationDescriptor]>,
    pub(crate) kernels: Box<[KernelDescriptor]>,
    /// `first * dtypes + second` to the promoted dtype index; the diagonal is the dtype itself.
    pub(crate) promotion_table: Box<[Option<u32>]>,
    /// `from * dtypes + to` to the installed cast.
    pub(crate) cast_table: CastTable,
    pub(super) dispatch_mode: DispatchMode,
    pub(super) numerics: Numerics,
    pub(super) disabled_features: Box<[KernelFeature]>,
    pub(super) cpu_features: CpuFeatures,
    pub(crate) fusion: bool,
    pub(crate) lowerings: Box<[LoweringDescriptor]>,
    pub(crate) generators: Box<[GeneratorDescriptor]>,
    pub(crate) gradient_support: GradientSupport,
    pub(super) revision: CatalogRevision,
}

impl Catalog {
    /// Backend registered for exactly this device instance, or `None` for a stale instance or a
    /// metadata-only device.
    pub fn device_backend(&self, device: DeviceInstance) -> Option<&Arc<dyn Device>> {
        self.device(device.id()).filter(|known| **known == device)?;
        self.device_backends[device.index() as usize].as_ref()
    }

    #[inline]
    pub(crate) fn device_accepts_dependencies(&self, device: DeviceInstance) -> bool {
        self.device_dependencies[device.index() as usize]
    }

    /// Token that identifies this catalog; ids from another catalog do not match it.
    #[inline]
    pub const fn token(&self) -> CatalogToken {
        self.token
    }

    /// Registered dtypes in id order.
    #[inline]
    pub fn dtypes(&self) -> &[Dtype] {
        &self.dtypes
    }

    /// Registered devices in id order.
    #[inline]
    pub fn devices(&self) -> &[DeviceInstance] {
        &self.devices
    }

    /// Dtype registered under `id`; `None` for an id from another catalog.
    #[inline]
    pub fn dtype(&self, id: CatalogDtypeId) -> Option<&Dtype> {
        if id.catalog() != self.token {
            return None;
        }
        self.dtypes.get(id.index() as usize)
    }

    /// Whether `identity` names a registered real floating dtype.
    ///
    /// The built-in `F32` and `F64` are recognized by the address of their identity name (two
    /// compares); any other identity is matched against the registered dtypes by that name and
    /// answered from its capabilities, so a downstream real float is found too. An identity
    /// built by hand rather than copied from a descriptor is not found and answers `false`.
    #[inline]
    pub(crate) fn is_real_float(&self, identity: DtypeIdentity) -> bool {
        let name = identity.name.as_ptr();
        ptr::eq(name, F32_DTYPE.identity().name.as_ptr())
            || ptr::eq(name, F64_DTYPE.identity().name.as_ptr())
            || self.registered_real_float(identity)
    }

    #[inline(never)]
    fn registered_real_float(&self, identity: DtypeIdentity) -> bool {
        self.dtypes
            .iter()
            .find(|dtype| ptr::eq(identity.name, dtype.identity().name))
            .is_some_and(|dtype| dtype.caps().real_float)
    }

    /// Catalog id of the registered dtype with `identity`, or `None` if there is none.
    pub fn lookup_dtype(&self, identity: DtypeIdentity) -> Option<CatalogDtypeId> {
        self.dtypes
            .iter()
            .position(|dtype| dtype.identity().same_as(identity))
            .map(|index| CatalogDtypeId::new(self.token, index as u32))
    }

    /// Device registered under `id`; `None` for an id from another catalog.
    #[inline]
    pub fn device(&self, id: CatalogDeviceId) -> Option<&DeviceInstance> {
        if id.catalog() != self.token {
            return None;
        }
        self.devices.get(id.index() as usize)
    }

    /// The registered device with `identity`, or `None` if there is none.
    pub fn lookup_device(&self, identity: DeviceIdentity) -> Option<&DeviceInstance> {
        self.devices
            .iter()
            .find(|device| device.identity().same_as(identity))
    }

    /// How the catalog chooses among registered kernels.
    #[inline]
    pub fn dispatch_mode(&self) -> &DispatchMode {
        &self.dispatch_mode
    }

    /// Numerics policy frozen into this catalog.
    #[inline]
    pub const fn numerics(&self) -> Numerics {
        self.numerics
    }

    /// Kernel features switched off when the catalog was built.
    #[inline]
    pub fn disabled_kernel_features(&self) -> &[KernelFeature] {
        &self.disabled_features
    }

    /// CPU SIMD features that kernel selection may use.
    #[inline]
    pub const fn cpu_features(&self) -> CpuFeatures {
        self.cpu_features
    }

    /// Stable digest of the installed identities and versions that tuning records depend on.
    ///
    /// Equal installations produce equal revisions in any process.
    #[inline]
    pub const fn revision(&self) -> CatalogRevision {
        self.revision
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Catalog>();
const _: () = assert_send_sync::<CatalogToken>();
