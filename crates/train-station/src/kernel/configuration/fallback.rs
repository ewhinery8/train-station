//! Why a schedule was chosen, and whether a bounded set admitted it.

#[cfg(doc)]
use super::ConfigurationSet;

/// Why this complete schedule was chosen.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum FallbackReason {
    /// Ordinary selection chose the preferred complete schedule.
    Selected,
    /// The tiny-work path chose a serial schedule.
    TinySerial,
    /// The live layout selected direct strided traversal.
    StridedDirect,
    /// Empty work selected the direct path.
    EmptyDirect,
    /// Grant binding recorded a smaller-team choice.
    SmallerGrant,
    /// The available worker limit excluded a larger team.
    InsufficientWorkers,
    /// An explicit dispatch request selected the schedule.
    Force,
    /// Catalog priority resolved an otherwise tied choice.
    PriorityTie,
    /// A compiled definition found no variant admitting the invocation and ran the
    /// entire ordinary definition.
    GuardMiss,
    /// Tracked inputs expanded the compiled definition with its recording rules.
    TrackedExpansion,
}

impl FallbackReason {
    /// Stable diagnostic name for the selection or fallback reason.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::TinySerial => "tiny-serial",
            Self::StridedDirect => "strided-direct",
            Self::EmptyDirect => "empty-direct",
            Self::SmallerGrant => "smaller-grant",
            Self::InsufficientWorkers => "insufficient-workers",
            Self::Force => "force",
            Self::PriorityTie => "priority-tie",
            Self::GuardMiss => "guard-miss",
            Self::TrackedExpansion => "tracked-expansion",
        }
    }
}

/// Result of inserting one schedule into a bounded [`ConfigurationSet`].
///
/// [`CandidateAdmission::Full`] means the schedule was not stored. Call
/// [`ConfigurationSet::prune`] before inserting a replacement. A full set never
/// drops a candidate silently.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CandidateAdmission {
    /// The complete schedule was stored in the set.
    Admitted,
    /// The set had no slot; the schedule was counted as omitted.
    Full,
}
