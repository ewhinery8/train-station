//! Reader policy for binary archives.
use crate::io::Limits;
use crate::io::binary::profile::ProfileRequirement;

/// Reader policy: finite limits plus optional strictness; defaults accept both profiles and
/// verify digests that are present.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ArchiveReadOptions {
    limits: Limits,
    profile: ProfileRequirement,
    require_digests: bool,
}

impl ArchiveReadOptions {
    #[inline]
    /// Accepts either profile under the supplied limits and verifies any present digests.
    pub const fn new(limits: Limits) -> Self {
        Self {
            limits,
            profile: ProfileRequirement::Any,
            require_digests: false,
        }
    }

    /// Expect Train Station data (or plain safetensors); a stripped marker is only detectable
    /// when the application demands the profile.
    #[inline]
    pub const fn require_profile(mut self, profile: ProfileRequirement) -> Self {
        self.profile = profile;
        self
    }

    /// Reject any selected entry that declares no digest.
    #[inline]
    pub const fn require_digests(mut self, required: bool) -> Self {
        self.require_digests = required;
        self
    }

    #[inline]
    /// Resource limits used to open and read the archive.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// Required archive profile, or acceptance of either profile.
    pub const fn profile_requirement(&self) -> ProfileRequirement {
        self.profile
    }

    #[inline]
    /// Whether every selected entry must declare a digest.
    pub const fn digests_required(&self) -> bool {
        self.require_digests
    }
}
