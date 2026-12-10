//! Device identity, catalog-local indices, and the built-in CPU device.

mod cpu;
mod memory;

pub use cpu::CpuDevice;
pub(crate) use memory::DeviceReleaseObservation;
pub use memory::{AllocationHandle, Device, DeviceMemory, MemoryKind, ReleaseConfirmation};

use crate::dtype::{CatalogToken, same_text};
use crate::runtime::Catalog;
use crate::{Layout, OperationIdentity, TensorError, TensorSpec};

impl Catalog {
    #[cold]
    pub(crate) fn operation_device_error(
        &self,
        operation: OperationIdentity,
        (inputs, error): (&[TensorSpec<&Layout>], TensorError),
    ) -> TensorError {
        use std::fmt::Write;

        let mut message = format!(
            "{}; operation {}@{}; requested devices: [",
            error.message(),
            operation.name,
            operation.version,
        );

        for (index, input) in inputs.iter().enumerate() {
            if index != 0 {
                message.push_str(", ");
            }
            write!(message, "{:?}", input.device).expect("String formatting is infallible");
        }

        message.push_str("]; available devices (registered): [");
        for (index, device) in self.devices().iter().enumerate() {
            if index != 0 {
                message.push_str(", ");
            }
            write!(message, "{:?}", device.identity()).expect("String formatting is infallible");
        }

        message.push(']');

        TensorError::new(error.kind(), message)
    }
}

/// Built-in CPU device: `"cpu"` / `"1.0.0"` / context `"host"` / host memory.
pub const CPU_DEVICE: DeviceIdentity = DeviceIdentity {
    name: "cpu",
    version: "1.0.0",
    context: "host",
    memory_domain: MemoryDomain::Host,
    context_instance: 0,
};

/// Memory space an allocation belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum MemoryDomain {
    /// Ordinary host memory.
    Host,
    /// Memory owned by an accelerator device.
    Device,
    /// Memory both the host and a device can address.
    Managed,
}

/// Backend name, version, static context family, memory domain and context instance.
/// Runtime-owned context labels can live on the provider while this identity stays `Copy`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeviceIdentity {
    pub(crate) name: &'static str,
    pub(crate) version: &'static str,
    pub(crate) context: &'static str,
    pub(crate) memory_domain: MemoryDomain,
    pub(crate) context_instance: u64,
}

impl DeviceIdentity {
    /// Names a static device context; runtime-owned contexts add an instance token.
    #[inline]
    pub const fn new(name: &'static str, version: &'static str, context: &'static str) -> Self {
        Self {
            name,
            version,
            context,
            memory_domain: MemoryDomain::Host,
            context_instance: 0,
        }
    }

    #[inline]
    /// Backend family name.
    pub const fn name(self) -> &'static str {
        self.name
    }

    #[inline]
    /// Replaces the backend family name.
    pub const fn with_name(mut self, name: &'static str) -> Self {
        self.name = name;
        self
    }

    #[inline]
    /// Backend semantic version.
    pub const fn version(self) -> &'static str {
        self.version
    }

    #[inline]
    /// Replaces the backend semantic version.
    pub const fn with_version(mut self, version: &'static str) -> Self {
        self.version = version;
        self
    }

    #[inline]
    /// Static context family label.
    pub const fn context(self) -> &'static str {
        self.context
    }

    #[inline]
    /// Replaces the static context family label.
    pub const fn with_context(mut self, context: &'static str) -> Self {
        self.context = context;
        self
    }

    #[inline]
    /// Memory space of allocations issued by this device.
    pub const fn memory_domain(self) -> MemoryDomain {
        self.memory_domain
    }

    #[inline]
    /// Selects the allocation memory space represented by this identity.
    pub const fn with_memory_domain(mut self, memory_domain: MemoryDomain) -> Self {
        self.memory_domain = memory_domain;
        self
    }

    #[inline]
    /// Process-local discriminator for independently owned contexts.
    pub const fn context_instance(self) -> u64 {
        self.context_instance
    }

    /// Distinguishes separately owned contexts with the same static context family.
    /// Zero is the default for a context identified entirely by its static names.
    #[inline]
    pub const fn with_context_instance(mut self, context_instance: u64) -> Self {
        self.context_instance = context_instance;
        self
    }

    /// `==`, settled by address when both identities were copied from one registration.
    #[inline]
    pub(crate) fn same_as(self, other: Self) -> bool {
        self.context_instance == other.context_instance
            && self.memory_domain == other.memory_domain
            && same_text(self.name, other.name)
            && same_text(self.version, other.version)
            && same_text(self.context, other.context)
    }
}

/// Catalog-local device index. Not a closed identity; pair with the issuing catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CatalogDeviceId {
    catalog: CatalogToken,
    index: u32,
}

/// Registered device: stable identity plus this catalog's local index.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeviceInstance {
    identity: DeviceIdentity,
    catalog: CatalogToken,
    index: u32,
}

impl CatalogDeviceId {
    pub(crate) const fn new(catalog: CatalogToken, index: u32) -> Self {
        Self { catalog, index }
    }

    /// Catalog this id belongs to.
    #[inline]
    pub const fn catalog(self) -> CatalogToken {
        self.catalog
    }

    /// Position in the catalog's device list.
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }
}

impl DeviceInstance {
    #[cfg(test)]
    pub(crate) const HOST_CPU: Self = Self {
        identity: CPU_DEVICE,
        catalog: CatalogToken::UNBOUND,
        index: 0,
    };

    pub(super) const fn new(identity: DeviceIdentity, catalog: CatalogToken, index: u32) -> Self {
        Self {
            identity,
            catalog,
            index,
        }
    }

    /// Name, version, context and memory domain of the device.
    #[inline]
    pub const fn identity(self) -> DeviceIdentity {
        self.identity
    }

    /// Catalog this device was registered in.
    #[inline]
    pub const fn catalog(self) -> CatalogToken {
        self.catalog
    }

    /// Position in the catalog's device list.
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Catalog-scoped id of this device.
    #[inline]
    pub const fn id(self) -> CatalogDeviceId {
        CatalogDeviceId::new(self.catalog, self.index)
    }

    /// Device name.
    #[inline]
    pub const fn name(self) -> &'static str {
        self.identity.name
    }

    /// Device version.
    #[inline]
    pub const fn version(self) -> &'static str {
        self.identity.version
    }

    /// Execution context the device belongs to.
    #[inline]
    pub const fn context(self) -> &'static str {
        self.identity.context
    }

    /// Memory space the device's allocations live in.
    #[inline]
    pub const fn memory_domain(self) -> MemoryDomain {
        self.identity.memory_domain
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<CatalogDeviceId>();
const _: () = assert_send_sync::<DeviceIdentity>();
const _: () = assert_send_sync::<DeviceInstance>();
const _: () = assert_send_sync::<MemoryDomain>();
