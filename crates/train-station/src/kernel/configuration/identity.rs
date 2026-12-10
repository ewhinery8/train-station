//! The stable name and version of a complete configuration.

/// Stable configuration identity consumed by dispatch, planning, and tuning.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConfigurationIdentity {
    pub(super) name: &'static str,
    pub(super) version: &'static str,
}

impl ConfigurationIdentity {
    /// Pairs a stable schedule name with the version defining its semantics.
    #[inline]
    pub const fn new(name: &'static str, version: &'static str) -> Self {
        Self { name, version }
    }

    /// Stable schedule name.
    #[inline]
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// Version of the complete schedule contract.
    #[inline]
    pub const fn version(self) -> &'static str {
        self.version
    }
}
