//! Process-local ownership and optional portable timing identity of a provider.

use std::any::TypeId;
use std::hash::{Hash, Hasher};

/// Process-local identity of a [`Provider`](crate::runtime::Provider): its Rust type, version and
/// optional instance.
///
/// The portable timing name does not take part in equality or hashing.
#[derive(Clone, Copy, Debug)]
pub struct ProviderIdentity {
    /// Rust type that implements the provider.
    pub type_id: TypeId,
    /// Semantic version of the provider.
    pub version: &'static str,
    portable_name: Option<&'static str>,
    instance: u64,
}

impl ProviderIdentity {
    /// Identity of provider type `T` at `version`.
    ///
    /// Providers start without a portable timing name, except the built-in CPU provider,
    /// which always has one.
    #[inline]
    pub fn of<T: 'static>(version: &'static str) -> Self {
        let type_id = TypeId::of::<T>();
        Self {
            type_id,
            version,
            portable_name: (type_id == TypeId::of::<crate::runtime::BuiltinCpuProvider>())
                .then_some("train-station::builtin-cpu"),
            instance: 0,
        }
    }

    /// Opts into portable tuning timings under a stable `namespace::implementation` name.
    ///
    /// The name and `version` must identify the implementation that actually runs, including
    /// any build choices that change its timing; change the version when that implementation
    /// changes. Imported timings are not admitted for an unqualified or empty name, or for a
    /// name shared by distinct provider types in one catalog.
    #[inline]
    #[must_use]
    pub const fn with_portable_name(mut self, name: &'static str) -> Self {
        self.portable_name = Some(name);
        self
    }

    #[inline]
    /// The portable timing name, or `None` if the provider has not declared one.
    pub const fn portable_name(&self) -> Option<&'static str> {
        self.portable_name
    }

    /// Process-local instance discriminator; zero denotes the provider type itself.
    #[inline]
    pub const fn instance(&self) -> u64 {
        self.instance
    }

    #[inline]
    #[cfg(any(feature = "cuda", test))]
    pub(crate) const fn with_instance(mut self, instance: u64) -> Self {
        self.instance = instance;
        self
    }
}

impl PartialEq for ProviderIdentity {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.type_id == other.type_id
            && self.version == other.version
            && self.instance == other.instance
    }
}

impl Eq for ProviderIdentity {}

impl Hash for ProviderIdentity {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.type_id.hash(state);
        self.version.hash(state);
        self.instance.hash(state);
    }
}

#[cfg(test)]
mod tests;
