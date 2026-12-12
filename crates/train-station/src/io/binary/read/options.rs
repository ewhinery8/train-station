//! Reader policy for binary archives.
use crate::io::Limits;
use crate::io::binary::profile::ProfileRequirement;

/// Settings for opening an archive: limits plus optional strictness.
///
/// The defaults accept both profiles, do not require digests and verify any digest an entry
/// declares.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ArchiveReadOptions {
    limits: Limits,
    profile: ProfileRequirement,
    require_digests: bool,
}

impl ArchiveReadOptions {
    #[inline]
    /// Options with the given limits and default strictness.
    pub const fn new(limits: Limits) -> Self {
        Self {
            limits,
            profile: ProfileRequirement::Any,
            require_digests: false,
        }
    }

    /// Requires an archive profile. Stripped metadata is detectable only when the profile is
    /// required to be [`ProfileRequirement::TrainStationV1`].
    #[inline]
    pub const fn require_profile(mut self, profile: ProfileRequirement) -> Self {
        self.profile = profile;
        self
    }

    /// Makes loading fail for any selected entry that declares no digest.
    #[inline]
    pub const fn require_digests(mut self, required: bool) -> Self {
        self.require_digests = required;
        self
    }

    #[inline]
    /// The limits used to open and read the archive.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// The required profile.
    pub const fn profile_requirement(&self) -> ProfileRequirement {
        self.profile
    }

    #[inline]
    /// Whether every selected entry must declare a digest.
    pub const fn digests_required(&self) -> bool {
        self.require_digests
    }
}
