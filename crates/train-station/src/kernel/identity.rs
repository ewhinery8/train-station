//! Kernel and feature identities and the registration metadata of a kernel.

use crate::operation::OperationIdentity;
use crate::runtime::ProviderIdentity;

/// Kernel name and semantic version, scoped to an operation and provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct KernelIdentity {
    /// Stable kernel name within its operation and provider.
    pub name: &'static str,
    /// Semantic version of the kernel implementation.
    pub version: &'static str,
}

/// Named capability required by a registered kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct KernelFeature {
    name: &'static str,
}

impl KernelFeature {
    /// Names a capability that a runtime may disable before selection.
    #[inline]
    pub const fn new(name: &'static str) -> Self {
        Self { name }
    }

    /// Capability name used for runtime feature matching.
    #[inline]
    pub const fn name(self) -> &'static str {
        self.name
    }
}

/// Registration metadata for
/// [`RuntimeBuilder::register_kernel`](crate::RuntimeBuilder::register_kernel).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct KernelSpec {
    /// Operation implemented by the registered kernel.
    pub operation: OperationIdentity,
    /// Kernel name and semantic version.
    pub identity: KernelIdentity,
    /// Selection tie-break priority; higher values win.
    pub priority: i32,
    /// Provider registering the implementation.
    pub provider: ProviderIdentity,
}
