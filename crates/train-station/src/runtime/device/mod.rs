//! Device identity, catalog-local indices, and the built-in CPU device.

mod cpu;
mod memory;

pub use cpu::CpuDevice;
pub(crate) use memory::DeviceReleaseObservation;
pub use memory::{AllocationHandle, Device, DeviceMemory, MemoryKind, ReleaseConfirmation};

use std::fmt;

use crate::TensorError;
use crate::dtype::{CatalogToken, same_text};
use crate::operation::{OperationIdentity, TensorSpec};
use crate::runtime::Catalog;
use crate::tensor::Layout;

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

        let mut shown: Vec<DeviceIdentity> = inputs.iter().map(|input| input.device).collect();
        shown.extend(self.devices().iter().map(|device| device.identity()));

        for (index, input) in inputs.iter().enumerate() {
            if index != 0 {
                message.push_str(", ");
            }
            write!(message, "{}", DeviceLabel::new(input.device, &shown))
                .expect("String formatting is infallible");
        }

        message.push_str("]; available devices (registered): [");
        for (index, device) in self.devices().iter().enumerate() {
            if index != 0 {
                message.push_str(", ");
            }
            write!(message, "{}", DeviceLabel::new(device.identity(), &shown))
                .expect("String formatting is infallible");
        }

        message.push(']');

        TensorError::new(error.kind(), message)
    }
}

/// Identity of the built-in CPU device: name `"cpu"`, version `"1.0.0"`, context `"host"`,
/// in host memory.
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

/// Identity of a device: backend name, version, context family, memory domain and context
/// instance.
///
/// The name, version and context are static strings so the identity stays `Copy`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeviceIdentity {
    pub(crate) name: &'static str,
    pub(crate) version: &'static str,
    pub(crate) context: &'static str,
    pub(crate) memory_domain: MemoryDomain,
    pub(crate) context_instance: u64,
}

impl DeviceIdentity {
    /// Creates a host-memory identity from a backend name, version and context family.
    ///
    /// Add [`with_context_instance`](Self::with_context_instance) for contexts owned at
    /// runtime and [`with_memory_domain`](Self::with_memory_domain) for non-host memory.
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
    /// Replaces the memory space of allocations issued by this device.
    pub const fn with_memory_domain(mut self, memory_domain: MemoryDomain) -> Self {
        self.memory_domain = memory_domain;
        self
    }

    #[inline]
    /// Process-local discriminator for independently owned contexts of one family.
    pub const fn context_instance(self) -> u64 {
        self.context_instance
    }

    /// Sets the discriminator that separates independently owned contexts of one family.
    ///
    /// Zero (the default) is for a context identified entirely by its static names.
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

/// Prints the short device name: the backend name, followed by `:<context instance>` when the
/// instance is nonzero (`cpu`, `cuda:1`). `{:?}` prints every field.
impl fmt::Display for DeviceIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name)?;
        if self.context_instance != 0 {
            write!(formatter, ":{}", self.context_instance)?;
        }

        Ok(())
    }
}

/// A device for an error message: its short name, or every field when another device in the
/// same message has the same short name but a different identity.
pub(crate) struct DeviceLabel<'a> {
    identity: DeviceIdentity,
    shown: &'a [DeviceIdentity],
}

impl<'a> DeviceLabel<'a> {
    /// Labels `identity` among the devices `shown` in the same message.
    #[inline]
    pub(crate) const fn new(identity: DeviceIdentity, shown: &'a [DeviceIdentity]) -> Self {
        Self { identity, shown }
    }
}

impl fmt::Display for DeviceLabel<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let is_ambiguous = self.shown.iter().any(|other| {
            *other != self.identity
                && other.name == self.identity.name
                && other.context_instance == self.identity.context_instance
        });
        if is_ambiguous {
            return write!(formatter, "{:?}", self.identity);
        }

        write!(formatter, "{}", self.identity)
    }
}

/// Index of a device within one catalog; it is only meaningful together with the issuing
/// catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CatalogDeviceId {
    catalog: CatalogToken,
    index: u32,
}

/// A device registered in a catalog: its [`DeviceIdentity`] plus the catalog-local index.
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

    /// Identity of the device: name, version, context, memory domain and context instance.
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

    /// Context family the device belongs to.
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

/// Prints the identity's short name, as [`DeviceIdentity`]'s `Display` does.
impl fmt::Display for DeviceInstance {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.identity, formatter)
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<CatalogDeviceId>();
const _: () = assert_send_sync::<DeviceIdentity>();
const _: () = assert_send_sync::<DeviceInstance>();
const _: () = assert_send_sync::<MemoryDomain>();
